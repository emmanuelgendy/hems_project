import os
import pickle

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# GPU enabled automatically by JAX

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax

from common import DEFAULT_STEPS, build_simulator, load_dataset, save_rewards, DATA_DIR
from envs.stoix_battery_env import StoixBatteryEnv, EnvState

HIDDEN_INIT = nn.initializers.orthogonal(jnp.sqrt(2.0))
OUTPUT_INIT = nn.initializers.orthogonal(0.01)

class Actor(nn.Module):
    action_dim: int
    hidden_width: int = 256

    @nn.compact
    def __call__(self, obs):
        x = nn.relu(nn.Dense(self.hidden_width, kernel_init=HIDDEN_INIT)(obs))
        x = nn.relu(nn.Dense(self.hidden_width, kernel_init=HIDDEN_INIT)(x))
        mean = nn.Dense(self.action_dim, kernel_init=OUTPUT_INIT, bias_init=nn.initializers.zeros)(x)
        log_std = nn.Dense(self.action_dim, kernel_init=HIDDEN_INIT)(x)
        return mean, jnp.clip(log_std, -5.0, 2.0)

class TwinQ(nn.Module):
    use_layer_norm: bool = False
    hidden_width: int = 256

    @nn.compact
    def __call__(self, obs, action):
        x = jnp.concatenate([obs, action], axis=-1)
        def head(y):
            y = nn.Dense(self.hidden_width, kernel_init=HIDDEN_INIT, use_bias=not self.use_layer_norm)(y)
            if self.use_layer_norm:
                y = nn.LayerNorm()(y)
            y = nn.relu(y)
            y = nn.Dense(self.hidden_width, kernel_init=HIDDEN_INIT, use_bias=not self.use_layer_norm)(y)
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
              updates_per_env_step=4, action_smoothness_weight=0.05, use_q_layer_norm=True,
              min_alpha=0.01, include_pv_forecast=True, hidden_width=256):
    # Train on the large (~679-day) split so episodes get genuine start-position variety
    # instead of always replaying the same fixed week (see 0_prepare_dataset.py).
    train_dataset = load_dataset(split="train")
    sim = build_simulator(initial_battery_soc=0.0)
    env = StoixBatteryEnv(simulator=sim, dataset=train_dataset, max_steps=DEFAULT_STEPS,
                           action_smoothness_weight=action_smoothness_weight,
                           include_pv_forecast=include_pv_forecast)

    rng = jax.random.PRNGKey(42)
    rng, reset_key, actor_key, q_key = jax.random.split(rng, 4)
    obs, env_state = env.reset(reset_key)
    obs_dim = obs.shape[0]
    action_dim = env.action_dim

    actor = Actor(action_dim, hidden_width=hidden_width)
    qnet = TwinQ(use_layer_norm=use_q_layer_norm, hidden_width=hidden_width)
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

    # Two eval envs sharing the trained actor: one on the training range itself
    # (in-sample, but no longer "the one week SAC only ever saw" since training now
    # explores ~679 days), one on the held-out range never touched during training.
    eval_env_in_sample = StoixBatteryEnv(simulator=sim, dataset=train_dataset, max_steps=DEFAULT_STEPS, is_eval=True,
                                          include_pv_forecast=include_pv_forecast)
    test_dataset = load_dataset(split="test")
    eval_env_held_out = StoixBatteryEnv(simulator=sim, dataset=test_dataset, max_steps=DEFAULT_STEPS, is_eval=True,
                                         include_pv_forecast=include_pv_forecast)
    return actor, actor_params, eval_env_in_sample, eval_env_held_out, sim, use_q_layer_norm

def evaluate(actor, actor_params, env, dataset, output_path=None, label="eval"):
    obs, env_state = env.reset(jax.random.PRNGKey(999))
    rewards = []
    soc_track = []
    prices_track = []

    for t in range(env.max_steps):
        mean, _ = actor.apply(actor_params, jnp.asarray(obs)[None, :])
        action = jnp.tanh(mean[0])
        obs, env_state, reward, done, info = env.step(jax.random.PRNGKey(0), env_state, action)

        rewards.append(float(reward))
        soc_track.append(float(info["soc"]))
        prices_track.append(float(dataset[t].price))

        if bool(done):
            break

    if output_path is not None:
        np.savez(output_path, rewards=rewards, soc=soc_track, prices=prices_track)
    print(f"SAC {label} return: {np.sum(rewards):.6f} raw ({np.sum(rewards) / 10:.3f} EUR)")
    return rewards, soc_track, prices_track

def save_checkpoint(actor_params, action_dim, use_q_layer_norm, path,
                     include_pv_forecast=False, hidden_width=256):
    with open(path, "wb") as f:
        pickle.dump({"actor_params": actor_params, "action_dim": action_dim,
                     "use_q_layer_norm": use_q_layer_norm,
                     "include_pv_forecast": include_pv_forecast,
                     "hidden_width": hidden_width}, f)
    print(f"Saved checkpoint to {path}")

def load_checkpoint(path):
    with open(path, "rb") as f:
        ckpt = pickle.load(f)
    actor = Actor(ckpt["action_dim"], hidden_width=ckpt.get("hidden_width", 256))
    return actor, ckpt["actor_params"], ckpt.get("include_pv_forecast", False)

def run_fixed_window(actor, actor_params, env, start_idx, do_nothing=False):
    """Runs one max_steps-length episode starting at an explicit dataset index
    (bypassing reset()'s random/is_eval=0 start), for multi-window evaluation."""
    sim_state = env.sim.reset()
    state = EnvState(
        sim_state=sim_state,
        time_idx=jnp.array(start_idx, dtype=jnp.int32),
        step_count=jnp.array(0, dtype=jnp.int32),
        prev_action=jnp.zeros((env.action_dim,), dtype=jnp.float32),
    )
    obs = env._get_obs_with_forecast(sim_state, jnp.array(start_idx))
    total = 0.0
    socs = []
    for t in range(env.max_steps):
        if do_nothing:
            action = jnp.zeros((env.action_dim,))
        else:
            mean, _ = actor.apply(actor_params, jnp.asarray(obs)[None, :])
            action = jnp.tanh(mean[0])
        obs, state, reward, done, info = env.step(jax.random.PRNGKey(0), state, action)
        total += float(reward)
        socs.append(float(info["soc"]))
        if bool(done):
            break
    return total / 10.0, socs

def multi_window_eval(actor, actor_params, sim, dataset, max_steps=DEFAULT_STEPS, n_windows=8, label="",
                       include_pv_forecast=False):
    """Compares SAC against a do-nothing baseline across several spread-out,
    (mostly) non-overlapping weeks, instead of trusting a single arbitrary window."""
    env = StoixBatteryEnv(simulator=sim, dataset=dataset, max_steps=max_steps, is_eval=True,
                           include_pv_forecast=include_pv_forecast)
    data_len = len(dataset)
    max_start = max(1, data_len - max_steps)
    starts = np.linspace(0, max_start, n_windows, dtype=int)

    sac_returns, base_returns = [], []
    for s in starts:
        r_sac, _ = run_fixed_window(actor, actor_params, env, int(s), do_nothing=False)
        r_base, _ = run_fixed_window(actor, actor_params, env, int(s), do_nothing=True)
        sac_returns.append(r_sac)
        base_returns.append(r_base)
    sac_returns = np.array(sac_returns)
    base_returns = np.array(base_returns)
    delta = sac_returns - base_returns

    print(f"--- {label}: {n_windows} weeks spread across the range ---")
    print(f"  start indices: {starts.tolist()}")
    print(f"  SAC return:    mean={sac_returns.mean():.3f} std={sac_returns.std():.3f} EUR  {np.round(sac_returns,3).tolist()}")
    print(f"  Do-nothing:    mean={base_returns.mean():.3f} std={base_returns.std():.3f} EUR  {np.round(base_returns,3).tolist()}")
    print(f"  SAC value-add: mean={delta.mean():.3f} std={delta.std():.3f} EUR/week  {np.round(delta,3).tolist()}")
    return sac_returns, base_returns

if __name__ == "__main__":
    actor, params, env_in_sample, env_held_out, sim, use_q_layer_norm = train_sac()
    include_pv_forecast = env_in_sample.include_pv_forecast
    save_checkpoint(params, env_in_sample.action_dim, use_q_layer_norm, DATA_DIR / "sac_final_checkpoint.pkl",
                     include_pv_forecast=include_pv_forecast)

    evaluate(actor, params, env_in_sample, load_dataset(split="train"),
             output_path=DATA_DIR / "sac_eval_in_sample.npz", label="in-sample (train range, single week)")
    evaluate(actor, params, env_held_out, load_dataset(split="test"),
             output_path=DATA_DIR / "sac_eval_held_out.npz", label="held-out (single week, never seen in training)")

    multi_window_eval(actor, params, sim, load_dataset(split="train"), n_windows=8, label="TRAIN range, multi-window",
                       include_pv_forecast=include_pv_forecast)
    multi_window_eval(actor, params, sim, load_dataset(split="test"), n_windows=8, label="HELD-OUT range, multi-window",
                       include_pv_forecast=include_pv_forecast)
