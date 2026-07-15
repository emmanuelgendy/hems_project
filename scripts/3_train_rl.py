import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax

from common import DEFAULT_STEPS, build_simulator, load_dataset, save_rewards, DATA_DIR
from envs.stoix_battery_env import StoixBatteryEnv

def preprocess_observation(obs):
    soc = obs[0:1] 
    price_forecast = obs[1:] 
    
    current_price = price_forecast[0:1] # Extract as an array of shape (1,)
    
    # 1. Relative prices (shape of the future)
    relative_prices = price_forecast - current_price[0]
    relative_prices = relative_prices / 0.50 
    
    # 2. Scaled absolute price (so the agent knows what it's paying right now!)
    scaled_current_price = current_price / 0.50
    
    # 3. Recombine: SOC, absolute current price, relative future prices
    new_obs = jnp.concatenate([soc, scaled_current_price, relative_prices])
    return new_obs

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


def make_update(actor, qnet, actor_opt, q_opt, gamma=0.995, alpha=0.02, tau=0.005):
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


def train_sac(total_steps=300_000, batch_size=256, start_steps=20_000):
    dataset = load_dataset()
    sim = build_simulator(initial_battery_soc=0.0)
    env = StoixBatteryEnv(simulator=sim, dataset=dataset, max_steps=DEFAULT_STEPS)

    rng = jax.random.PRNGKey(42)
    rng, reset_key, actor_key, q_key = jax.random.split(rng, 4)
    obs, env_state = env.reset(reset_key)
    obs = preprocess_observation(obs)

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
    update = make_update(actor, qnet, actor_opt, q_opt)
    buffer = ReplayBuffer(100_000, obs_dim, action_dim)

    episode_return = 0.0
    for step in range(1, total_steps + 1):
        rng, action_key, env_key, update_key = jax.random.split(rng, 4)

        if step <= start_steps:
            action = jax.random.uniform(action_key, (action_dim,), minval=-1.0, maxval=1.0)
        else:
            action, _ = sample_action(actor, actor_params, jnp.asarray(obs)[None, :], action_key)
            action = action[0]

        next_obs, next_env_state, reward, done, _ = env.step(env_key, env_state, action)
        next_obs = preprocess_observation(next_obs)

        scaled_reward = float(reward) #* 0.1

        buffer.add(obs, action, scaled_reward, next_obs, done)
        episode_return += float(scaled_reward)
        obs, env_state = next_obs, next_env_state

        if bool(done):
            print(f"step={step} episode_return={episode_return:.6f}")
            rng, reset_key = jax.random.split(rng)
            obs, env_state = env.reset(reset_key)
            obs = preprocess_observation(obs)
            episode_return = 0.0

        if len(buffer) >= batch_size:
            batch = buffer.sample(batch_size)
            actor_params, q_params, q_target_params, actor_state, q_state, rng, q_loss, actor_loss = update(
                actor_params, q_params, q_target_params, actor_state, q_state, batch, update_key
            )
            if step % 1000 == 0:
                print(f"step={step} q_loss={float(q_loss):.6f} actor_loss={float(actor_loss):.6f}")
    eval_env = StoixBatteryEnv(simulator=sim, dataset=dataset, max_steps=DEFAULT_STEPS, is_eval=True)

    return actor, actor_params, eval_env


def evaluate(actor, actor_params, env):
    obs, env_state = env.reset(jax.random.PRNGKey(999))
    obs = preprocess_observation(obs)
    rewards = []
    soc_track = []      # <--- NEW: Track SOC
    prices_track = []   # <--- NEW: Track Prices
    
    # Get the dataset to pull real prices for the plot
    dataset = load_dataset()
    
    for t in range(env.max_steps):
        mean, _ = actor.apply(actor_params, jnp.asarray(obs)[None, :])
        action = jnp.tanh(mean[0])
        obs, env_state, reward, done, info = env.step(jax.random.PRNGKey(0), env_state, action)
        obs = preprocess_observation(obs)
        
        rewards.append(float(reward))
        soc_track.append(float(info["soc"]))               # Extract SOC from env info
        prices_track.append(float(dataset[t].price))       # Extract price from dataset
        
        if bool(done):
            break
            
    # Save everything into a dictionary file so we can plot it later
    np.savez(DATA_DIR / "sac_eval_data.npz", 
             rewards=rewards, 
             soc=soc_track, 
             prices=prices_track)
             
    print(f"SAC evaluation return: {np.sum(rewards):.6f}")


if __name__ == "__main__":
    actor, params, env = train_sac()
    evaluate(actor, params, env)
