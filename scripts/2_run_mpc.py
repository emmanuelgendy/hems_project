import argparse
import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path

from common import (
    DEFAULT_STEPS,
    MPC_HORIZON,
    build_simulator,
    load_dataset,
    stack_pytree,
    save_rewards,
    DATA_DIR
)
from energysim.utils import objectives
from energysim.control.mpc_solver import JAX_MPC_Solver
from energysim.core.shared.data_structs import SystemState, SystemActions, ExogenousData


def run_mpc(steps=DEFAULT_STEPS, horizon=MPC_HORIZON, out=None, terminal_soc_weight=None):
    print(f"Starting compiled JAX-MPC evaluation (Horizon={horizon})...")

    dataset = load_dataset()
    all_exo = stack_pytree([dataset[i] for i in range(len(dataset))])

    sim_template = build_simulator(initial_battery_soc=0.0)
    initial_sim = sim_template.reset()

    n_rooms = len(sim_template.thermal.config.room_air_indices)
    hard_phys_min, hard_phys_max = objectives.build_battery_only_bounds(
        N_horizon=horizon,
        n_rooms=n_rooms,
        b_conf=sim_template.battery.config,
    )

    mpc = JAX_MPC_Solver(
        N_horizon=horizon,
        simulator_template=sim_template,
        phys_min=hard_phys_min,
        phys_max=hard_phys_max
    )
    #mpc = JAX_MPC_Solver(N_horizon=horizon, simulator_template=sim_template)

    if terminal_soc_weight is not None:
        # Diagnostic variant: rebuild the QP's static data with the terminal-SOC
        # penalty zeroed out, so MPC optimizes the exact same raw linear
        # arbitrage reward SAC is trained/scored on (no realism-motivated
        # terminal shaping). Doesn't touch EnergySim's solver code.
        mpc.qp_static = objectives.build_battery_qp_static_data(
            N_horizon=horizon,
            b_conf=mpc.b_conf,
            r_conf=mpc.r_conf,
            dt_seconds=mpc.dt_seconds,
            terminal_soc_weight=terminal_soc_weight,
        )

    max_steps = min(steps, len(dataset) - horizon)
    step_indices = jnp.arange(max_steps)

    def debug_print(i, state: SystemState, action: SystemActions, cost, exo: ExogenousData):
        if i % 25 == 0:
            print(f"Completed {int(i)}/{max_steps} MPC steps | Step Cost: {float(cost):.4f} | BatSOC: {float(state.battery.soc):.2f}")

    def scan_step(carry, idx):
        current_sim, = carry
        
        exo_forecast = jax.tree.map(
            lambda arr: jax.lax.dynamic_slice_in_dim(arr, idx, horizon), 
            all_exo
        )
        exo_current = jax.tree.map(lambda arr: arr[idx], all_exo)
        
        action = mpc.solve(
            current_sim=current_sim,
            exo_forecast=exo_forecast, 
            warm_start_norm_actions=None
        )
        
        new_sim, outputs = current_sim.step(action, exo_current)
        
        cost = objectives.f_stage_cost(
            current_state=current_sim.state,
            next_state=new_sim.state,
            actions=action,
            outputs=outputs,
            exogenous=exo_current,
            configs=current_sim.configs,
            dt_seconds=current_sim.dt_seconds
        )
        
        jax.debug.callback(debug_print, idx, current_sim.state, action, cost, exo_current)
        
        next_carry = (new_sim, )
        output_metrics = {
            "cost": cost,
            "bat_soc": new_sim.battery.soc,
            "price": exo_current.price
        }
        return next_carry, output_metrics

    print("--- Running Compiled MPC Simulation (This will be very fast!) ---")
    initial_carry = (initial_sim, )
    
    final_carry, history_dict = jax.lax.scan(
        scan_step, 
        initial_carry, 
        step_indices
    )
    print("--- Simulation Complete ---")

    costs = np.asarray(history_dict["cost"])
    rewards = -costs 
    soc = np.asarray(history_dict["bat_soc"])
    prices = np.asarray(history_dict["price"])

    if out is None:
        base = "mpc_rewards" if steps == DEFAULT_STEPS and horizon == MPC_HORIZON else "mpc_rewards_smoke"
        out = f"{base}_pure_econ.npy" if terminal_soc_weight == 0.0 else f"{base}.npy"
    save_rewards(out, rewards)
    
    npz_out = DATA_DIR / out.replace('.npy', '_eval_data_adjusted1.npz')
    np.savez(npz_out, rewards=rewards, soc=soc, prices=prices)
    print(f"Saved detailed SOC and Price behavior to {npz_out}")

    print(f"MPC episode return: {np.sum(rewards):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--horizon", type=int, default=MPC_HORIZON)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--terminal-soc-weight",
        type=float,
        default=None,
        help="Override the MPC QP's terminal-SOC penalty weight (0.0 = pure economic "
             "arbitrage, matching the raw linear reward SAC is trained/scored on).",
    )
    args = parser.parse_args()
    run_mpc(
        steps=args.steps,
        horizon=args.horizon,
        out=args.out,
        terminal_soc_weight=args.terminal_soc_weight,
    )