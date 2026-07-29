import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# GPU enabled automatically by JAX

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax

from common import DEFAULT_STEPS, build_simulator, load_dataset, save_rewards, DATA_DIR
from envs.stoix_battery_env import StoixBatteryEnv

HIDDEN_INIT = nn.initializers.orthogonal(jnp.sqrt(2.0))
OUTPUT_INIT = nn.initializers.orthogonal(0.01)

class Actor(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, obs):
        x = nn.relu(nn.Dense(256, kernel_init=HIDDEN_INIT)(obs))
        x = nn.relu(nn.Dense(256, kernel_init=HIDDEN_INIT)(x))
        mean = nn.Dense(self.action_dim, kernel_init=OUTPUT_INIT, bias_init=nn.initializers.zeros)(x)
        log_std = nn.Dense(self.action_dim, kernel_init=HIDDEN_INIT)(x)
        return mean, jnp.clip(log_std, -5.0, 2.0)

class TwinQ(nn.Module):
    use_layer_norm: bool = False

    @nn.compact
    def __call__(self, obs, action):
        x = jnp.concatenate([obs, action], axis=-1)
        def head(y):
            y = nn.Dense(256, kernel_init=HIDDEN_INIT, use_bias=not self.use_layer_norm)(y)
            if self.use_layer_norm:
                y = nn.LayerNorm()(y)
            y = nn.relu(y)
            y = nn.Dense(256, kernel_init=HIDDEN_INIT, use_bias=not self.use_layer_norm)(y)
            if self.use_layer_norm:
                y = nn.LayerNorm()(y)
            y = nn.relu(y)
            return nn.Dense(1, kernel_init=HIDDEN_INIT)(y).squeeze(-1)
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

def make_update(actor, qnet, actor_opt, q_opt, alpha_opt, target_entropy, gamma=0.995, tau=0.001, min_alpha=0.05):
    min_log_alpha = jnp.log(min_alpha)

    @jax.jit
    def update(actor_params, q_params, q_target_params, log_alpha, actor_state, q_state, alpha_state, batch, key):
        obs, actions, rewards, next_obs, dones = batch
        key, next_key, actor_key = jax.random.split(key, 3)
        alpha = jnp.exp(log_alpha)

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
            loss = jnp.mean(alpha * logp - jnp.minimum(q1, q2))
            return loss, logp

        (actor_loss, actor_logp), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_params)
        actor_updates, actor_state = actor_opt.update(actor_grads, actor_state, actor_params)
        actor_params = optax.apply_updates(actor_params, actor_updates)

        # Auto-tuned entropy coefficient: adjusts alpha so mean policy entropy tracks target_entropy
        def alpha_loss_fn(log_alpha_param):
            return -jnp.mean(log_alpha_param * (jax.lax.stop_gradient(actor_logp) + target_entropy))

        alpha_loss, alpha_grad = jax.value_and_grad(alpha_loss_fn)(log_alpha)
        alpha_updates, alpha_state = alpha_opt.update(alpha_grad, alpha_state, log_alpha)
        log_alpha = optax.apply_updates(log_alpha, alpha_updates)
        log_alpha = jnp.maximum(log_alpha, min_log_alpha)  # floor so entropy can't collapse to 0

        q_target_params = soft_update(q_target_params, q_params, tau)
        return (actor_params, q_params, q_target_params, log_alpha,
                actor_state, q_state, alpha_state, key, q_loss, actor_loss, alpha_loss)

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

def get_chunked_rollout(actor, env, rollout_steps=1000, start_steps=20_000):
    def step_fn(carry, _):
        current_obs, current_env_state, current_key, actor_params, global_step = carry
        current_key, step_key, action_key, reset_key, uniform_key = jax.random.split(current_key, 5)

        is_random = global_step < start_steps
        random_action = jax.random.uniform(uniform_key, (env.action_dim,), minval=-1.0, maxval=1.0)

        mean, log_std = actor.apply(actor_params, current_obs[None, :])
        std = jnp.exp(log_std)
        noise = jax.random.normal(action_key, mean.shape)
        actor_action = jnp.tanh(mean + noise * std)[0]

        action = jax.lax.select(is_random, random_action, actor_action)

        next_obs, next_env_state, reward, done, _ = env.step(step_key, current_env_state, action)

        reset_obs, reset_env_state = env.reset(reset_key)
        effective_next_obs = jax.lax.select(done, reset_obs, next_obs)
        effective_next_env_state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), reset_env_state, next_env_state)

        transition = (current_obs, action, reward, effective_next_obs, done)
        return (effective_next_obs, effective_next_env_state, current_key, actor_params, global_step + 1), transition

    return jax.jit(lambda o, s, k, p, g: jax.lax.scan(step_fn, (o, s, k, p, g), None, length=rollout_steps))

def train_sac(total_steps=300_000, batch_size=256, chunk_size=1000, start_steps=20_000,
              updates_per_env_step=4, action_smoothness_weight=0.02, use_q_layer_norm=False,
              min_alpha=0.01):
    dataset = load_dataset()
    sim = build_simulator(initial_battery_soc=0.0)
    env = StoixBatteryEnv(simulator=sim, dataset=dataset, max_steps=DEFAULT_STEPS,
                           action_smoothness_weight=action_smoothness_weight)

    rng = jax.random.PRNGKey(42)
    rng, reset_key, actor_key, q_key = jax.random.split(rng, 4)
    obs, env_state = env.reset(reset_key)
    obs_dim = obs.shape[0]
    action_dim = env.action_dim

    actor = Actor(action_dim)
    qnet = TwinQ(use_layer_norm=use_q_layer_norm)
    actor_params = actor.init(actor_key, jnp.zeros((1, obs_dim), dtype=jnp.float32))
    q_params = qnet.init(q_key, jnp.zeros((1, obs_dim), dtype=jnp.float32), jnp.zeros((1, action_dim), dtype=jnp.float32))
    q_target_params = jax.tree.map(lambda x: x.copy(), q_params)

    # Auto-tuned entropy coefficient: start at alpha=1.0 (log_alpha=0), let it anneal toward target_entropy=-action_dim
    log_alpha = jnp.array(0.0, dtype=jnp.float32)
    target_entropy = -float(action_dim)
    # min_alpha default (0.01) was lowered from Uli's 0.05: that floor was actively binding for this
    # near-deterministic bang-bang task and measurably hurt raw arbitrage capture

    # Gradient clipping (global-norm 10.0) chained before Adam, matching the reference implementation
    actor_opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(3e-4))
    q_opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(3e-4))
    alpha_opt = optax.adam(3e-4)
    actor_state = actor_opt.init(actor_params)
    q_state = q_opt.init(q_params)
    alpha_state = alpha_opt.init(log_alpha)

    update = make_update(actor, qnet, actor_opt, q_opt, alpha_opt, target_entropy, gamma=0.995, tau=0.001, min_alpha=min_alpha)
    buffer = ReplayBuffer(100_000, obs_dim, action_dim)
    compiled_rollout = get_chunked_rollout(actor, env, chunk_size, start_steps)

    print("Starting fast GPU-native chunked SAC training...")
    global_step = 0

    for chunk in range(total_steps // chunk_size):
        (obs, env_state, rng, actor_params, global_step), transitions = compiled_rollout(obs, env_state, rng, actor_params, global_step)
        obs_b, action_b, reward_b, next_obs_b, done_b = transitions

        # Push chunk transitions into replay buffer
        for i in range(chunk_size):
            buffer.add(
                np.asarray(obs_b[i]),
                np.asarray(action_b[i]),
                float(reward_b[i]),
                np.asarray(next_obs_b[i]),
                float(done_b[i])
            )

        # Perform online updates corresponding to this chunk (update-to-data ratio = updates_per_env_step)
        if len(buffer) >= batch_size:
            for _ in range(chunk_size * updates_per_env_step):
                rng, update_key = jax.random.split(rng)
                batch = buffer.sample(batch_size)
                (actor_params, q_params, q_target_params, log_alpha,
                 actor_state, q_state, alpha_state, rng, q_loss, actor_loss, alpha_loss) = update(
                    actor_params, q_params, q_target_params, log_alpha,
                    actor_state, q_state, alpha_state, batch, update_key
                )

        current_step = (chunk + 1) * chunk_size
        if current_step % 10000 == 0:
            print(f"Completed step={current_step}/{total_steps} | q_loss={float(q_loss):.6f} "
                  f"actor_loss={float(actor_loss):.6f} alpha={float(jnp.exp(log_alpha)):.4f}")

    eval_env = StoixBatteryEnv(simulator=sim, dataset=dataset, max_steps=DEFAULT_STEPS, is_eval=True)
    return actor, actor_params, eval_env

def evaluate(actor, actor_params, env, output_path=None):
    obs, env_state = env.reset(jax.random.PRNGKey(999))
    rewards = []
    soc_track = []
    prices_track = []
    dataset = load_dataset()

    for t in range(env.max_steps):
        mean, _ = actor.apply(actor_params, jnp.asarray(obs)[None, :])
        action = jnp.tanh(mean[0])
        obs, env_state, reward, done, info = env.step(jax.random.PRNGKey(0), env_state, action)

        rewards.append(float(reward))
        soc_track.append(float(info["soc"]))
        prices_track.append(float(dataset[t].price))

        if bool(done):
            break

    output_path = output_path or (DATA_DIR / "sac_eval_data_adjusted5.npz")
    np.savez(output_path, rewards=rewards, soc=soc_track, prices=prices_track)
    print(f"SAC evaluation return: {np.sum(rewards):.6f}")

if __name__ == "__main__":
    actor, params, env = train_sac()
    evaluate(actor, params, env)
