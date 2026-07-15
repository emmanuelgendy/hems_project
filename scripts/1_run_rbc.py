import numpy as np

from common import DEFAULT_STEPS, build_simulator, exo_at, load_dataset, save_rewards, stack_pytree, step_with_reward, zero_action


def run_rbc():
    print("Starting canonical battery RBC evaluation...")
    dataset = load_dataset()
    all_exo = stack_pytree([dataset[i] for i in range(len(dataset))])
    prices = np.asarray([float(dataset[i].price) for i in range(len(dataset))])

    low_price = np.quantile(prices, 0.35)
    high_price = np.quantile(prices, 0.65)

    sim = build_simulator(initial_battery_soc=0.0).reset()
    n_rooms = len(sim.thermal.config.room_air_indices)
    max_power_w = sim.battery.config.max_power_w
    rewards = []
    soc_track = []
    prices_track = []

    steps = min(DEFAULT_STEPS, len(dataset))
    for t in range(steps):
        exo = exo_at(all_exo, t)
        price = float(exo.price)
        soc = float(sim.state.battery.soc)

        if price <= low_price and soc < 0.98:
            battery_power_w = max_power_w
        elif price >= high_price and soc > 0.02:
            battery_power_w = -max_power_w
        else:
            battery_power_w = 0.0

        action = zero_action(n_rooms, battery_power_w)
        sim, reward, _ = step_with_reward(sim, action, exo)
        
        rewards.append(reward)
        soc_track.append(soc)
        prices_track.append(price)

    save_rewards("rbc_rewards.npy", rewards)
    
    # Save the detailed npz file for the behavior plot
    from common import DATA_DIR
    np.savez(DATA_DIR / "rbc_eval_data.npz", rewards=rewards, soc=soc_track, prices=prices_track)
    
    print(f"RBC episode return: {np.sum(rewards):.6f}")

if __name__ == "__main__":
    run_rbc()
