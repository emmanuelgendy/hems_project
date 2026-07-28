from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import DATA_DIR, PRICE_WEIGHT, discounted_returns


def load_rewards(filename):
    path = DATA_DIR / filename
    if not path.exists():
        if filename == 'sac_eval_data_adjusted4.npz' and (DATA_DIR / 'rl_rewards.npz').exists():
            return np.load(DATA_DIR / 'rl_rewards.npz')['rewards']
        print(f"Missing {path}. Run the corresponding script first.")
        return None
        
    data = np.load(path)
    return data['rewards'] if path.suffix == '.npz' else data


def plot_comparison(gamma=0.99):
    series = {
        "RBC": load_rewards("rbc_eval_data.npz"),
        "MPC": load_rewards("mpc_rewards_eval_data_adjusted1.npz"),
        "MPC (pure-econ)": load_rewards("mpc_rewards_pure_econ_eval_data_adjusted1.npz"),
        "SAC": load_rewards("sac_eval_data_adjusted5.npz"),
    }
    series = {k: v for k, v in series.items() if v is not None}
    if not series:
        return

    # Controllers were evaluated over different episode lengths (MPC needs a
    # lookahead horizon of true future data, so it stops short of the dataset
    # end). Comparing summed/total returns across different lengths is not
    # apples-to-apples, so truncate every series to the shortest available
    # length before scoring or plotting.
    min_len = min(len(r) for r in series.values())
    original_lens = {name: len(r) for name, r in series.items()}
    series = {name: r[:min_len] for name, r in series.items()}

    print(f"\nTruncating all series to {min_len} steps for a fair comparison "
          f"(original lengths: {original_lens})")
    print("\nSummary (reward units are scaled by PRICE_WEIGHT="
          f"{PRICE_WEIGHT}; euro columns divide it back out)")
    print("method,steps,episode_return,mean_reward,total_return_eur,eur_per_step,G0_discounted")
    for name, rewards in series.items():
        returns = discounted_returns(rewards, gamma)
        total = np.sum(rewards)
        mean = np.mean(rewards)
        print(f"{name},{len(rewards)},{total:.6f},{mean:.6f},"
              f"{total / PRICE_WEIGHT:.6f},{mean / PRICE_WEIGHT:.6f},{returns[0]:.6f}")

    plt.figure(figsize=(12, 6))
    for name, rewards in series.items():
        plt.plot(discounted_returns(rewards, gamma), label=name, linewidth=2)

    plt.title("Controller Comparison: Discounted Return")
    plt.xlabel("Time step")
    plt.ylabel("G_t")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    out = DATA_DIR / "comparison_plot_adjusted5.png"
    plt.tight_layout()
    plt.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_comparison()
