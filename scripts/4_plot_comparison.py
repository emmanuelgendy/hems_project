from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import DATA_DIR, discounted_returns


def load_rewards(filename):
    path = DATA_DIR / filename
    if not path.exists():
        # Fallback in case rl_rewards.npy was used instead of sac_eval_data.npz
        if filename == 'sac_eval_data.npz' and (DATA_DIR / 'rl_rewards.npy').exists():
            return np.load(DATA_DIR / 'rl_rewards.npy')
        print(f"Missing {path}. Run the corresponding script first.")
        return None
        
    data = np.load(path)
    # Extract the 'rewards' array if it's an .npz dictionary archive
    return data['rewards'] if path.suffix == '.npz' else data


def plot_comparison(gamma=0.99):
    series = {
        "RBC": load_rewards("rbc_rewards.npy"),
        "MPC": load_rewards("mpc_rewards.npy"),
        "SAC": load_rewards("sac_eval_data.npz"),
    }
    series = {k: v for k, v in series.items() if v is not None}
    if not series:
        return

    print("\nSummary")
    print("method,steps,episode_return,G0_discounted")
    for name, rewards in series.items():
        returns = discounted_returns(rewards, gamma)
        print(f"{name},{len(rewards)},{np.sum(rewards):.6f},{returns[0]:.6f}")

    plt.figure(figsize=(12, 6))
    for name, rewards in series.items():
        plt.plot(discounted_returns(rewards, gamma), label=name, linewidth=2)

    plt.title("Controller Comparison: Discounted Return")
    plt.xlabel("Time step")
    plt.ylabel("G_t")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    out = DATA_DIR / "comparison_plot.png"
    plt.tight_layout()
    plt.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_comparison()
