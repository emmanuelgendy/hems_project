import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# CRITICAL: GPU is unblocked
# os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax

from common import DEFAULT_STEPS, build_simulator, load_dataset, save_rewards, DATA_DIR
from envs.stoix_battery_env import StoixBatteryEnv

# ---------------------------------------------------------
# 1. Neural Networks & Buffer (Your Exact Logic)
# ---------------------------------------------------------
class Actor(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, obs):
        x = nn.relu(nn.Dense(256)(obs))
        x = nn.relu(nn.Dense(256)(x))
        mean = nn.Dense(self.action_dim)(x)
        log_std = nn.Dense(self.action_dim)(x)
        return mean, jnp.clip(log_std, -5.0, 2.0)

class TwinQ(nn.Module):
    @nn.compact
    def __call__(self, obs, action):
        x = jnp.concatenate([obs, action], axis=-1)

        def head(y):
            y = nn.relu(nn.Dense(256)(y))
            y = nn.relu(nn.Dense(256)(y))
            return nn.Dense(1)(y).squeeze(-1)

        return head(x), head(x)

def sample_action(actor, params, obs, key):
    mean, log_std = actor.apply(params, obs)
    std = jnp.exp(log_std)
    noise = jax.random.normal(key, mean.shape)
    pre_tanh = mean + noise * std
    action = jnp.tanh(pre_tanh)
    gaussian_logp = -0.5 * (((pre_tanh - mean) / (std + 1e-8)) ** 2 + 2 * log_std + jnp.log(2 * jnp.pi))
    logp = jnp.sum(gaussian_logp - jnp.log(1.0 - action**2 + 1e-6), axis=-1)
    return action, logp

def soft_update(target, source, tau):
    return jax.tree.map(lambda t, s: (1.0 - tau) * t + tau * s, target, source)

def make_update(actor, qnet, actor_opt, q_opt, gamma=0.995, alpha=0.002, tau=0.005):
    @jax.jit
    def update(actor_params, q_params, q_target_params, actor_state, q_state, batch, key):
        obs, actions, rewards, next_obs, dones = batch
        key, next_key, actor_key = jax.random.split(key, 3)

        def q_loss_fn(params):
            next_actions, next_logp = sample_action(actor, actor_params, next_obs, next_key)
            tq1, tq2 = qnet.apply(q_target_params, next_obs, next_actions)
            target_q = rewards + gamma * (1.0 - dones) * (jnp.minimum(tq1, tq2) - alpha * next_logp)
            q1, q2 = qnet.apply(params, obs, actions)
            return jnp.mean((q1 - target_q) ** 2 + (q2 - target_q) ** 2)

        q_loss, q_grads = jax.value_and_grad(q_loss_fn)(q_params)
        q_updates, q_state = q_opt.update(q_grads, q_state, q_params)
        q_params = optax.apply_updates(q_params, q_updates)

        def actor_loss_fn(params):
            sampled_actions, logp = sample_action(actor, params, obs, actor_key)
            q1, q2 = qnet.apply(q_params, obs, sampled_actions)
            return jnp.mean(alpha * logp - jnp.minimum(q1, q2))

        actor_loss, actor_grads = jax.value_and_grad(actor_loss_fn)(actor_params)
        actor_updates, actor_state = actor_opt.update(actor_grads, actor_state, actor_params)
        actor_params = optax.apply_updates(actor_params, actor_updates)
        q_target_params = soft_update(q_target_params, q_params, tau)
        return actor_params, q_params, q_target_params, actor_state, q_state, key, q_loss, actor_loss

    return update

def make_multi_update(single_update_fn):
    @jax.jit
    def multi_update(actor_params, q_params, q_target_params, actor_state, q_state, batched_batches, key):
        def scan_fn(carry, batch):
            ap, qp, qtp, ast, qst, k = carry
            k, update_key = jax.random.split(k)
            
            # Execute the single update step
            ap, qp, qtp, ast, qst, _, q_loss, a_loss = single_update_fn(
                ap, qp, qtp, ast, qst, batch, update_key
            )
            return (ap, qp, qtp, ast, qst, k), (q_loss, a_loss)
        
        # Initial state before the 100 updates
        carry = (actor_params, q_params, q_target_params, actor_state, q_state, key)
        
        # JAX executes all 100 updates instantly on the GPU
        carry, losses = jax.lax.scan(scan_fn, carry, batched_batches)
        
        ap, qp, qtp, ast, qst, k = carry
        q_losses, actor_losses = losses
        
        # Return the mean loss of the 100 updates for printing
        return ap, qp, qtp, ast, qst, k, jnp.mean(q_losses), jnp.mean(actor_losses)
        
    return multi_update

class ReplayBuffer:
    def __init__(self, size, obs_dim, action_dim):
        self.size = size
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((size, action_dim), dtype=np.float32)
        self.rewards = np.zeros((size,), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.dones = np.zeros((size,), dtype=np.float32)
        self.pos = 0
        self.full = False

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.pos] = np.asarray(obs, dtype=np.float32)
        self.actions[self.pos] = np.asarray(action, dtype=np.float32)
        self.rewards[self.pos] = float(reward)
        self.next_obs[self.pos] = np.asarray(next_obs, dtype=np.float32)
        self.dones[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.size
        self.full = self.full or self.pos == 0

    def __len__(self):
        return self.size if self.full else self.pos

    def sample(self, batch_size):
        idx = np.random.randint(0, len(self), size=batch_size)
        return (
            jnp.asarray(self.obs[idx]),
            jnp.asarray(self.actions[idx]),
            jnp.asarray(self.rewards[idx]),
            jnp.asarray(self.next_obs[idx]),
            jnp.asarray(self.dones[idx]),
        )
    
    def sample_multi(self, batch_size, num_batches):
        """Samples multiple batches at once for faster GPU transfer."""
        # idx shape: (num_batches, batch_size)
        idx = np.random.randint(0, len(self), size=(num_batches, batch_size))
        return (
            jnp.asarray(self.obs[idx]),
            jnp.asarray(self.actions[idx]),
            jnp.asarray(self.rewards[idx]),
            jnp.asarray(self.next_obs[idx]),
            jnp.asarray(self.dones[idx]),
        )

# ---------------------------------------------------------
# 2. Preprocessing & Fast Compiled Rollouts 
# ---------------------------------------------------------
@jax.jit
def preprocess_observation(obs):
    soc = obs[0:1]
    price_forecast = obs[1:]
    current_price = price_forecast[0]
    relative_prices = price_forecast - current_price
    return jnp.concatenate([soc, relative_prices], axis=-1)

def get_fast_rollout(actor, env, rollout_steps=100):
    def step_fn(carry, _):
        current_obs, current_env_state, current_key, actor_params = carry
        current_key, step_key, action_key, reset_key = jax.random.split(current_key, 4)

        # 1. Preprocess
        processed_obs = preprocess_observation(current_obs)

        # 2. Act
        action, _ = sample_action(actor, actor_params, processed_obs[None, :], action_key)
        action = action[0]

        # 3. Step
        next_obs, next_env_state, reward, done, info = env.step(step_key, current_env_state, action)
        
        # 4. Auto-Reset Logic (CRITICAL: Because 1 million steps > 672 env steps)
        # If the environment hits 'done', we instantly reset it inside the GPU loop
        reset_obs, reset_env_state = env.reset(reset_key)
        next_obs = jax.lax.select(done, reset_obs, next_obs)
        # Use jax.tree.map to properly reset the structured env_state
        next_env_state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), reset_env_state, next_env_state)

        transition = (processed_obs, action, reward, next_obs, done)
        return (next_obs, next_env_state, current_key, actor_params), transition

    return jax.jit(lambda o, s, k, p: jax.lax.scan(step_fn, (o, s, k, p), None, length=rollout_steps))

# ---------------------------------------------------------
# 3. High-Speed Training Loop
# ---------------------------------------------------------
def train_sac(total_steps=1_000_000, batch_size=512, rollout_steps=100):
    # --- 1. Environment & Network Initialization ---
    dataset = load_dataset()
    sim = build_simulator(initial_battery_soc=0.0)
    env = StoixBatteryEnv(simulator=sim, dataset=dataset, max_steps=DEFAULT_STEPS)

    rng = jax.random.PRNGKey(42)
    rng, reset_key, actor_key, q_key = jax.random.split(rng, 4)
    obs, env_state = env.reset(reset_key)

    obs_dim = obs.shape[0]
    action_dim = env.action_dim

    actor = Actor(action_dim)
    qnet = TwinQ()
    
    actor_params = actor.init(actor_key, jnp.zeros((1, obs_dim), dtype=jnp.float32))
    q_params = qnet.init(q_key, jnp.zeros((1, obs_dim), dtype=jnp.float32), jnp.zeros((1, action_dim), dtype=jnp.float32))
    q_target_params = jax.tree.map(lambda x: x.copy(), q_params)

    actor_opt = optax.adam(3e-4)
    q_opt = optax.adam(3e-4)
    actor_state = actor_opt.init(actor_params)
    q_state = q_opt.init(q_params)
    
    buffer = ReplayBuffer(100_000, obs_dim, action_dim)
    
    # --- 2. GPU Compilation ---
    # Compile the standard single update, then wrap it in the multi-update loop
    single_update = make_update(actor, qnet, actor_opt, q_opt)
    multi_update = make_multi_update(single_update)
    
    # Compile the fast rollout generator
    compiled_rollout = get_fast_rollout(actor, env, rollout_steps)
    
    print("Starting ultra-fast JAX chunked training on GPU with Multi-Update...")

    episode_return = 0.0

    # --- 3. The Main Training Loop ---
    # Instead of looping 1 million times, we loop 10,000 times taking 100 steps each
    for chunk in range(total_steps // rollout_steps):
        
        # A. GPU simulates N steps instantly
        (obs, env_state, rng, actor_params), transitions = compiled_rollout(obs, env_state, rng, actor_params)
        obs_batch, action_batch, reward_batch, next_obs_batch, done_batch = transitions

        # B. Add to Python Buffer (Optimized)
        # Vectorize the preprocessing so we process all 100 next_obs on the GPU at once
        processed_next_obs_batch = jax.vmap(preprocess_observation)(next_obs_batch)

        for i in range(rollout_steps):
            scaled_reward = float(reward_batch[i]) * 100.0
            
            buffer.add(
                obs_batch[i], 
                action_batch[i], 
                scaled_reward, 
                processed_next_obs_batch[i], 
                done_batch[i]
            )
            
            episode_return += scaled_reward
            
            if bool(done_batch[i]):
                episode_return = 0.0 # Actual env reset is handled inside JAX

        # C. Update Networks (The Fast Way)
        if len(buffer) >= batch_size:
            # Grab 100 batches in ONE go from the NumPy array
            batched_batches = buffer.sample_multi(batch_size, rollout_steps)
            
            rng, update_key = jax.random.split(rng)
            
            # Send all 100 batches to the GPU in ONE massive command
            actor_params, q_params, q_target_params, actor_state, q_state, rng, q_loss, actor_loss = multi_update(
                actor_params, q_params, q_target_params, actor_state, q_state, batched_batches, update_key
            )

        # D. Logging
        if (chunk * rollout_steps) % 1000 == 0 and len(buffer) >= batch_size:
            print(f"step={chunk * rollout_steps} q_loss={float(q_loss):.6f} actor_loss={float(actor_loss):.6f}")

    # --- 4. Finalizing ---
    eval_env = StoixBatteryEnv(simulator=sim, dataset=dataset, max_steps=DEFAULT_STEPS, is_eval=True)
    return actor, actor_params, eval_env

# ---------------------------------------------------------
# 4. Fast Compiled Evaluation (Saving exactly how you wanted)
# ---------------------------------------------------------
def evaluate(actor, actor_params, env):
    obs, env_state = env.reset(jax.random.PRNGKey(999))
    dataset = load_dataset()
    
    def step_fn(carry, _):
        current_obs, current_env_state = carry
        
        # Preprocess eval observations too!
        processed_obs = preprocess_observation(current_obs)
        
        # Deterministic evaluation (no random sampling)
        mean, _ = actor.apply(actor_params, processed_obs[None, :])
        action = jnp.tanh(mean[0])
        
        next_obs, next_env_state, reward, done, info = env.step(jax.random.PRNGKey(0), current_env_state, action)
        
        return (next_obs, next_env_state), (reward, info["soc"])

    # Push all 672 evaluation steps to the GPU at once
    compiled_scan = jax.jit(lambda o, s: jax.lax.scan(step_fn, (o, s), None, length=env.max_steps))
    _, (rewards, socs) = compiled_scan(obs, env_state)
    
    # Extract back to Python lists for saving
    rewards_list = rewards.tolist()
    soc_track = socs.tolist()
    prices_track = [float(dataset[t].price) for t in range(env.max_steps)]
    
    # Save exact same output format
    np.savez(DATA_DIR / "sac_eval_data_adjusted5.npz", 
             rewards=rewards_list, 
             soc=soc_track, 
             prices=prices_track)
             
    print(f"SAC evaluation return: {np.sum(rewards_list):.6f}")

if __name__ == "__main__":
    actor, params, env = train_sac()
    evaluate(actor, params, env)