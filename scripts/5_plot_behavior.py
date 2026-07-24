import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from common import DATA_DIR

def plot_behavior():
    sac_path = DATA_DIR / "sac_eval_data_adjusted1.npz"
    if not sac_path.exists():
        print("SAC data not found. Run scripts/3_train_rl.py first.")
        return
    sac_data = np.load(sac_path)
    
    mpc_path = DATA_DIR / "mpc_rewards_eval_data_adjusted1.npz"
    if mpc_path.exists():
        mpc_data = np.load(mpc_path)
    else:
        mpc_data = None
        print("MPC data not found. Run scripts/2_run_mpc.py to include it.")
        
    rbc_path = DATA_DIR / "rbc_eval_data.npz"
    if rbc_path.exists():
        rbc_data = np.load(rbc_path)
    else:
        rbc_data = None
        print("RBC data not found. Ensure scripts/1_run_rbc.py is run to include it.")
    
    plot_steps = 576 
    
    prices = sac_data["prices"][:plot_steps]
    sac_soc = sac_data["soc"][:plot_steps]

    fig, ax1 = plt.subplots(figsize=(12, 6))

    color = 'tab:red'
    ax1.set_xlabel('Time Steps (15-min intervals)')
    ax1.set_ylabel('Grid Price (€)', color=color)
    ax1.plot(prices, color=color, linestyle='--', alpha=0.3, label="Price")
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  
    ax2.set_ylabel('Battery State of Charge (SOC)', color='black')
    
    ax2.plot(sac_soc, color='tab:blue', linewidth=2.5, label="RL (SAC) SOC")
    
    if mpc_data is not None:
        mpc_soc = mpc_data["soc"][:plot_steps]
        ax2.plot(mpc_soc, color='tab:green', linewidth=2.0, linestyle='-.', label="Optimal MPC SOC")
        
    if rbc_data is not None:
        rbc_soc = rbc_data["soc"][:plot_steps]
        ax2.plot(rbc_soc, color='tab:orange', linewidth=2.0, linestyle=':', label="RBC SOC")

    ax2.tick_params(axis='y', labelcolor='black')
    ax2.set_ylim(-0.05, 1.05) # SOC goes from 0 to 1

    fig.tight_layout()
    plt.title("How the Controllers Respond to Grid Prices")
    plt.grid(True, alpha=0.3)
    
    # Combine legends from both Y-axes
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

    out_path = DATA_DIR / "soc_behavior_plot_adjusted4.png"
    plt.savefig(out_path)
    print(f"Saved SOC behavior plot to {out_path}!")

if __name__ == "__main__":
    plot_behavior()