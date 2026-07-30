# HEMS Project

A benchmark harness for comparing Home Energy Management System (HEMS)
controllers — rule-based, optimization-based, and learned — on the same
building simulation, dataset, and reward.

Every controller runs against the same [EnergySim](https://github.com/Hosseini97/EnergySim)
JAX-native simulator, the same 15-minute-resolution price/weather dataset,
and the same reward (price cost + thermal-comfort cost), so their returns are
directly comparable. The house is a 2-room RC-network model with a heat
pump, air conditioner, thermal storage, PV, and a battery; today every
controller in this repo only actuates the battery, leaving HVAC actions at
zero.

## Controllers

| # | Script | Controller | Approach |
|---|--------|------------|----------|
| 1 | [`scripts/1_run_rbc.py`](scripts/1_run_rbc.py) | Rule-Based Controller (RBC) | Charges the battery when price is in the bottom 35% and discharges when it's in the top 35% (simple price-quantile heuristic, no learning or optimization). |
| 2 | [`scripts/2_run_mpc.py`](scripts/2_run_mpc.py) | Model Predictive Control (MPC) | Uses EnergySim's differentiable `JAX_MPC_Solver` to solve a receding-horizon (96-step) QP against the true future prices at every step — the closest thing this repo has to an optimal, clairvoyant baseline. |
| 3 | [`scripts/3_train_sac.py`](scripts/3_train_sac.py) | Soft Actor-Critic (SAC) | A from-scratch JAX/Flax SAC implementation (twin Q-critics, auto-tuned entropy temperature, tanh-squashed Gaussian policy) trained on a `StoixBatteryEnv` wrapper around EnergySim, with a 96-step price forecast folded into the observation. |
| 4 | [`scripts/4_plot_comparison.py`](scripts/4_plot_comparison.py) | — | Plots discounted return over time for every controller that has saved evaluation data, on one chart. |
| 5 | [`scripts/5_plot_behavior.py`](scripts/5_plot_behavior.py) | — | Plots battery state-of-charge against the grid price over time, overlaying RBC/MPC/SAC so you can see *how* each controller times the market, not just its final score. |

`scripts/3_train_sac.py` was renamed from `3_train_rl.py` because SAC is the
only algorithm it trains — the name now matches the content instead of the
generic "RL" label.

## Repository layout

```
.
├── data/                      # datasets + everything scripts read/write
│   └── sample_data_with_weather.csv   # price + weather time series all controllers are evaluated on
│                               # (the only tracked file here — generated .npz/.png outputs are git-ignored)
├── scripts/
│   ├── common.py               # shared setup: simulator/dataset builders, reward helpers, save/load conventions
│   ├── 1_run_rbc.py
│   ├── 2_run_mpc.py
│   ├── 3_train_sac.py
│   ├── 4_plot_comparison.py
│   └── 5_plot_behavior.py
├── src/
│   ├── envs/
│   │   ├── build_my_house.py       # defines the 2-room RC-network house (thermal capacities, resistances, gain mappings)
│   │   └── stoix_battery_env.py    # single-agent JAX env wrapper around EnergySim, used for SAC training/eval
│   ├── controllers/             # reserved for future controller implementations
│   └── utils/                   # reserved for shared utilities
└── requirements.txt
```

## Setup

This project depends on [EnergySim](https://github.com/Hosseini97/EnergySim),
which is installed as an editable local package, so it must be cloned as a
sibling (or otherwise available) on your machine before installing
`requirements.txt`.

```bash
pip install -r requirements.txt
```

`requirements.txt` currently points at a local path
(`-e /home/emmanuel-gendy/Documents/EnergySim`) — update that path if you're
setting this up on a different machine. If you manage JAX/CUDA separately,
install EnergySim without its dependencies and add the rest by hand instead:

```bash
pip install -e /path/to/EnergySim --no-deps
pip install equinox jaxopt flax optax pandas matplotlib
```

## Running the comparison pipeline

Run the scripts in order from the repo root:

```bash
python scripts/1_run_rbc.py
python scripts/2_run_mpc.py
python scripts/3_train_sac.py
python scripts/4_plot_comparison.py
python scripts/5_plot_behavior.py
```

For a fast MPC smoke test before committing to the full 672-step run:

```bash
python scripts/2_run_mpc.py --steps 1 --horizon 4
```

Each script writes its rewards/state-of-charge/price history to `data/` as an
`.npz` file (`rbc_eval_data.npz`, `mpc_rewards_eval_data.npz`,
`sac_eval_data.npz`); the plotting scripts read whichever of those files are
present, so you can run controllers in any order and re-plot at any time.

**Important:** all controllers must be scored on the same convention —
per-step reward, not return — and `scripts/4_plot_comparison.py` computes
discounted returns itself. Don't save returns for one method and raw rewards
for another.

## What's implemented

- A shared simulator/dataset/reward setup (`scripts/common.py`) that every
  controller evaluates against, so returns are comparable.
- A price-quantile RBC baseline.
- A receding-horizon MPC baseline with access to true future prices — the
  benchmark the learned controller is trying to approach.
- A JAX/Flax SAC implementation trained on a forecast-augmented battery
  environment.
- Comparison and behavior plotting scripts.

## What's left to do

- **HVAC control.** Every controller here only actuates the battery; the
  heat pump, AC, and thermal storage actions are hard-coded to zero. Bringing
  thermal comfort into the control loop (and reward) is the natural next
  scope expansion.
- **More learned baselines.** PPO and other algorithms should be added as new
  `scripts/N_train_<algo>.py` scripts that save per-step rewards using the
  same `.npz` convention as SAC, so `4_plot_comparison.py` and
  `5_plot_behavior.py` work with them unmodified.
- **`src/controllers/` and `src/utils/` are currently empty** — as more
  controllers are added, shared logic (e.g. price-quantile thresholds,
  observation preprocessing) belongs there instead of being duplicated across
  scripts.
- **Fair-comparison bookkeeping.** MPC needs a lookahead horizon of real
  future data, so its evaluation episode is shorter than RBC/SAC's; make sure
  any new controller's evaluation script is explicit about its episode length
  so comparisons stay truncated to the shortest common length.
