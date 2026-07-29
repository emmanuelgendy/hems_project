import os
# os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import equinox as eqx
from typing import Tuple, Dict, Any

from energysim.core.shared.data_structs import SystemActions
from energysim.rl.helpers import extract_obs
import energysim.utils.objectives as obj

class EnvState(eqx.Module):
    sim_state: Any
    time_idx: jnp.ndarray
    step_count: jnp.ndarray
    prev_action: jnp.ndarray

class StoixBatteryEnv:
    """A single-agent JAX environment wrapper for battery control compatible with Stoix"""

    def __init__(self, simulator, dataset, max_steps=672, is_eval=False, action_smoothness_weight=0.0):
        self.sim = simulator
        self.data_len = len(dataset)
        self.max_steps = min(max_steps, self.data_len)
        self.is_eval = is_eval
        # Penalizes |action_t - action_{t-1}|^2 to discourage chattering between
        # full-charge/full-discharge on consecutive steps. 0.0 = no penalty (pure economic reward).
        self.action_smoothness_weight = action_smoothness_weight
        self.n_rooms = len(simulator.configs[0].room_air_indices)
        self.room_indices = jnp.array(simulator.configs[0].room_air_indices)
        self.max_battery_power_w = simulator.battery.config.max_power_w
        
        def stack_pytree(list_of_trees):
            return jax.tree.map(lambda *args: jnp.stack(args), *list_of_trees)
        
        history_exo_list = [dataset[i] for i in range(len(dataset))]
        self.all_exo = stack_pytree(history_exo_list)
        
        # CORRECTED: n_rooms + 5 (base) + 1 (current price) + 96 (forecast)
        self.obs_dim = self.n_rooms + 5 + 1 + 96  
        self.action_dim = 1              

    def _get_obs_with_forecast(self, sim_state, t: jnp.ndarray) -> jnp.ndarray:
        exo = jax.tree.map(lambda x: x[t], self.all_exo)
        base_obs = extract_obs(sim_state, exo, self.room_indices)
        
        horizon = 96
        max_start_idx = self.data_len - horizon
        start_idx = jnp.minimum(t, max_start_idx)
        
        price_forecast = jax.lax.dynamic_slice_in_dim(self.all_exo.price, start_idx, horizon)
        
        # Safe Preprocessing inside the environment
        current_price = price_forecast[0]
        relative_price_forecast = (price_forecast - current_price) / 0.50
        scaled_current_price = jnp.array([current_price / 0.50])
        
        return jnp.concatenate([base_obs, scaled_current_price, relative_price_forecast])

    def reset(self, key: jax.random.PRNGKey) -> Tuple[jnp.ndarray, EnvState]:
        sim_state = self.sim.reset()
        max_start_idx = max(1, self.data_len - self.max_steps)
        
        start_idx = jax.lax.select(
            self.is_eval,
            jnp.array(0, dtype=jnp.int32),
            jax.random.randint(key, shape=(), minval=0, maxval=max_start_idx)
        )
        
        env_state = EnvState(
            sim_state=sim_state,
            time_idx=start_idx,
            step_count=jnp.array(0, dtype=jnp.int32),
            prev_action=jnp.zeros((self.action_dim,), dtype=jnp.float32),
        )
        obs = self._get_obs_with_forecast(sim_state, start_idx)
        return obs, env_state

    def step(self, key: jax.random.PRNGKey, env_state: EnvState, action: jnp.ndarray) -> Tuple[jnp.ndarray, EnvState, jnp.ndarray, jnp.ndarray, Dict]:
        del key
        t = jnp.minimum(env_state.time_idx, self.data_len - 1)
        exo_current = jax.tree.map(lambda x: x[t], self.all_exo)
        curr_sim_state = env_state.sim_state

        clipped_action = jnp.reshape(jnp.clip(action, -1.0, 1.0), (self.action_dim,))
        bat_w = jnp.squeeze(clipped_action) * self.max_battery_power_w
        capacity_ws = curr_sim_state.battery.config.capacity_kwh * 3600000.0 
        dt = curr_sim_state.dt_seconds
        current_soc = curr_sim_state.state.battery.soc
        
        max_charge_w = (1.0 - current_soc) * capacity_ws / dt
        max_discharge_w = -(current_soc * capacity_ws) / dt
        bat_w = jnp.clip(bat_w, max_discharge_w, max_charge_w)
        
        sys_actions = SystemActions(
            battery_power_w=bat_w, 
            heat_pump_power_w=jnp.zeros(self.n_rooms, dtype=jnp.float32), 
            ac_power_w=jnp.zeros(self.n_rooms, dtype=jnp.float32), 
            storage_discharge_w=jnp.zeros(self.n_rooms, dtype=jnp.float32)
        )
        
        next_sim_state, outputs = curr_sim_state.step(sys_actions, exo_current)
        cost = obj.f_stage_cost(
            current_state=curr_sim_state.state, next_state=next_sim_state.state,
            actions=sys_actions, outputs=outputs, exogenous=exo_current,
            configs=curr_sim_state.configs, dt_seconds=curr_sim_state.dt_seconds,
        )
        smoothness_penalty = self.action_smoothness_weight * jnp.sum(
            jnp.square(clipped_action - env_state.prev_action)
        )
        reward = -cost - smoothness_penalty
        next_t = env_state.time_idx + 1
        next_env_state = EnvState(
            sim_state=next_sim_state,
            time_idx=next_t,
            step_count=env_state.step_count + 1,
            prev_action=clipped_action,
        )

        done = next_env_state.step_count >= self.max_steps
        next_obs_t = jnp.minimum(next_t, self.data_len - 1)
        next_obs = self._get_obs_with_forecast(next_sim_state, next_obs_t)

        info = {"cost": cost, "bat_power_w": bat_w, "soc": next_sim_state.battery.soc}
        return next_obs, next_env_state, reward, done, info