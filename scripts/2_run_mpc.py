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


def run_mpc(steps=DEFAULT_STEPS, horizon=MPC_HORIZON, out=None):
    print(f"Starting compiled JAX-MPC evaluation (Horizon={horizon})...")
    
    # 1. Setup using YOUR common.py to ensure 100% match with RL and RBC datasets
    dataset = load_dataset()
    all_exo = stack_pytree([dataset[i] for i in range(len(dataset))])
    
    sim_template = build_simulator(initial_battery_soc=0.0)
    initial_sim = sim_template.reset()
    
    mpc = JAX_MPC_Solver(N_horizon=horizon, simulator_template=sim_template)

    # We stop the loop early so the final step still has a full HORIZON of future data
    max_steps = min(steps, len(dataset) - horizon)
    step_indices = jnp.arange(max_steps)

    # 2. Define a clean Debug Callback
    def debug_print(i, state: SystemState, action: SystemActions, cost, exo: ExogenousData):
        if i % 25 == 0:
            print(f"Completed {int(i)}/{max_steps} MPC steps | Step Cost: {float(cost):.4f} | BatSOC: {float(state.battery.soc):.2f}")

    # 3. Define Compiled Scan Step (Dariush's XLA magic)
    def scan_step(carry, idx):
        current_sim, = carry
        
        # Carve out the FORECAST and CURRENT data natively in JAX
        exo_forecast = jax.tree.map(
            lambda arr: jax.lax.dynamic_slice_in_dim(arr, idx, horizon), 
            all_exo
        )
        exo_current = jax.tree.map(lambda arr: arr[idx], all_exo)
        
        # Solve Optimal Control Problem
        action = mpc.solve(
            current_sim=current_sim,
            exo_forecast=exo_forecast, 
            warm_start_norm_actions=None
        )
        
        # Step Simulator
        new_sim, outputs = current_sim.step(action, exo_current)
        
        # Calculate Cost externally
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
    
    # Run the entire simulation in a single compiled XLA call
    final_carry, history_dict = jax.lax.scan(
        scan_step, 
        initial_carry, 
        step_indices
    )
    print("--- Simulation Complete ---")

    # 4. Extract and Save Data for the Plotting Scripts
    costs = np.asarray(history_dict["cost"])
    rewards = -costs  # Remember: Reward is negative cost!
    soc = np.asarray(history_dict["bat_soc"])
    prices = np.asarray(history_dict["price"])

    # Save standard .npy file for 4_plot_comparison.py
    if out is None:
        out = "mpc_rewards.npy" if steps == DEFAULT_STEPS and horizon == MPC_HORIZON else "mpc_rewards_smoke.npy"
    save_rewards(out, rewards)
    
    # Save the detailed .npz file for 5_plot_behavior.py
    npz_out = DATA_DIR / out.replace('.npy', '_eval_data.npz')
    np.savez(npz_out, rewards=rewards, soc=soc, prices=prices)
    print(f"Saved detailed SOC and Price behavior to {npz_out}")

    print(f"MPC episode return: {np.sum(rewards):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--horizon", type=int, default=MPC_HORIZON)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run_mpc(steps=args.steps, horizon=args.horizon, out=args.out)