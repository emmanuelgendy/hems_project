from __future__ import annotations

import os
import sys
from pathlib import Path

# os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "sample_data_with_weather.csv"
# Full-range train/held-out-test split built by 0_prepare_dataset.py (see that script
# for how it addresses the original single fixed 7-day window having no start-position
# variety and no genuine held-out evaluation set).
TRAIN_CSV_PATH = DATA_DIR / "sac_train_data.csv"
HELD_OUT_TEST_CSV_PATH = DATA_DIR / "sac_held_out_test_data.csv"
ENERGYSIM_SRC = Path("/home/emmanuel-gendy/Documents/EnergySim/src")
HEMS_SRC = PROJECT_ROOT / "src"

for path in (str(HEMS_SRC), str(ENERGYSIM_SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)

from envs.build_my_house import create_2_room_house
from energysim.control.mpc_solver import JAX_MPC_Solver
from energysim.core.data.dataset import SimulationDataset
from energysim.core.shared.data_structs import (
    AirConditionerConfig,
    BatteryConfig,
    HeatPumpConfig,
    PVConfig,
    RewardConfig,
    SystemActions,
    ThermalStorageConfig,
)
from energysim.sim.simulator import JAXSimulator
from energysim.utils import objectives

DT_SECONDS = 900
DEFAULT_STEPS = 672
MPC_HORIZON = 96
PRICE_WEIGHT = 10.0  # reward scaling factor; divide raw reward sums by this to get real Euros


def stack_pytree(list_of_trees):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *list_of_trees)


def load_dataset(split: str = "original") -> SimulationDataset:
    """split: 'original' (the legacy single fixed week), 'train', or 'test' (held-out)."""
    path = {"original": CSV_PATH, "train": TRAIN_CSV_PATH, "test": HELD_OUT_TEST_CSV_PATH}[split]
    return SimulationDataset(str(path), dt_seconds=DT_SECONDS)


def build_simulator(initial_battery_soc: float = 0.0) -> JAXSimulator:
    return JAXSimulator(
        dt_seconds=DT_SECONDS,
        t_config=create_2_room_house(),
        r_config=RewardConfig(price_weight=PRICE_WEIGHT, comfort_weight=50.0),
        b_config=BatteryConfig(),
        hp_config=HeatPumpConfig(),
        ac_config=AirConditionerConfig(),
        ts_config=ThermalStorageConfig(),
        pv_config=PVConfig(model_type="passthrough"),
        initial_battery_soc=initial_battery_soc,
    )


def zero_action(n_rooms: int, battery_power_w=0.0) -> SystemActions:
    return SystemActions(
        battery_power_w=jnp.asarray(battery_power_w, dtype=jnp.float32),
        heat_pump_power_w=jnp.zeros((n_rooms,), dtype=jnp.float32),
        ac_power_w=jnp.zeros((n_rooms,), dtype=jnp.float32),
        storage_discharge_w=jnp.zeros((n_rooms,), dtype=jnp.float32),
    )


def exo_at(all_exo, t: int):
    return jax.tree.map(lambda x: x[t], all_exo)


def forecast_at(all_exo, t: int, horizon: int):
    max_start = int(all_exo.price.shape[0]) - horizon
    start = min(max(t, 0), max_start)
    return jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, start, horizon), all_exo)


def step_with_reward(sim: JAXSimulator, action: SystemActions, exo):
    next_sim, outputs = sim.step(action, exo)
    cost = objectives.f_stage_cost(
        current_state=sim.state,
        next_state=next_sim.state,
        actions=action,
        outputs=outputs,
        exogenous=exo,
        configs=sim.configs,
        dt_seconds=sim.dt_seconds,
    )
    reward = -cost
    return next_sim, float(reward), float(cost)


def discounted_returns(rewards, gamma: float = 0.99):
    rewards = np.asarray(rewards, dtype=np.float64)
    returns = np.zeros_like(rewards)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = rewards[i] + gamma * running
        returns[i] = running
    return returns


def save_rewards(name: str, rewards):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / name
    np.save(path, np.asarray(rewards, dtype=np.float64))
    print(f"Saved {path}")


def make_mpc(
    sim_template: JAXSimulator,
    horizon: int = MPC_HORIZON,
    maxiter: int = 500,
    tol: float = 1e-3,
) -> JAX_MPC_Solver:
    return JAX_MPC_Solver(
        N_horizon=horizon,
        simulator_template=sim_template,
        maxiter=maxiter,
        tol=tol,
    )
