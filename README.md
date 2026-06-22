# Stochastic Reliability Modeling for H100 GPU Clusters

> A unified, reproducible pipeline that models the health and failure dynamics of data-center GPUs using the full family of Markov and decision-process methods — from discrete-time chains to reinforcement learning and partial observability.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-1.24+-013243?logo=numpy&logoColor=white">
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-1.10+-8CAAE6?logo=scipy&logoColor=white">
  <img alt="pytest" src="https://img.shields.io/badge/tested_with-pytest-0A9EDC?logo=pytest&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

**Author:** Ayoub Aarab

---

## Overview

Modern GPU clusters degrade and fail in ways that are noisy, partially observable, and history-dependent. This project builds a single coherent framework that treats GPU reliability as a stochastic process and analyzes it through seven complementary lenses, all sharing the same canonical state/action space and the same simulated (or real) telemetry.

The result is a reproducible research pipeline that can be run end-to-end, section-by-section (ideal for an oral defense), or as a minimal "evidence bundle" of mandatory figures and CSVs.

### Methods Implemented

| Method | Module | What it answers |
|--------|--------|-----------------|
| **DTMC** | [src/models/dtmc.py](src/models/dtmc.py) | Discrete-time transitions, absorption, stationary distribution, MTTF |
| **CTMC** | [src/models/ctmc.py](src/models/ctmc.py) | Continuous-time reliability/survival via the generator matrix exponential |
| **HMM (discrete)** | [src/models/hmm_discrete.py](src/models/hmm_discrete.py) | Hidden-state inference from telemetry (Forward + Viterbi) |
| **HMM (continuous)** | [src/models/hmm_continuous.py](src/models/hmm_continuous.py) | Filtering over irregularly-timed events |
| **MDP** | [src/models/mdp.py](src/models/mdp.py) | Optimal maintenance policy via value iteration |
| **RL** | [src/models/rl.py](src/models/rl.py) | Learned control: Q-learning, SARSA, TD(0), TD(λ), R-learning |
| **POMDP** | [src/models/pomdp.py](src/models/pomdp.py) | Belief-state updates and action selection under partial observability |
| **Non-Markovian** | [src/models/non_markov.py](src/models/non_markov.py) | History-sensitive risk (age + cumulative ECC) beyond the Markov assumption |

---

## The State & Action Model

All models share one canonical world, defined in [src/core/config.py](src/core/config.py) — the single source of truth for every assumption.

**Health states**

`Healthy` → `Degraded` → `MaintenanceRequired` → `FailedRecoverable` → `FailedPermanent` *(absorbing)*

**Control actions**

| Action | Intended effect |
|--------|-----------------|
| `keep_running` | Baseline, no intervention |
| `power_cap` | Reduce thermal/electrical stress, slow degradation |
| `checkpoint` | Reduce risk of unrecoverable failure |
| `reboot` | Attempt recovery from a recoverable failure |
| `isolate_maintain` | Service a node needing maintenance |

Telemetry emissions (temperature, utilization, power draw, ECC counts, XID codes, retired pages) are sampled per state, making the hidden health state inferable from observable signals.

---

## Results Gallery

<table>
  <tr>
    <td align="center"><img src="results/sections/dtmc/dtmc_transition_heatmap.png" width="360"><br><sub>DTMC empirical transition matrix</sub></td>
    <td align="center"><img src="results/sections/ctmc/ctmc_survival.png" width="360"><br><sub>CTMC survival / reliability curve</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="results/sections/hmm/hmm_forward_posterior.png" width="360"><br><sub>HMM forward posterior over states</sub></td>
    <td align="center"><img src="results/sections/mdp/mdp_policy_matrix.png" width="360"><br><sub>MDP optimal policy matrix</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="results/sections/rl/rl_convergence.png" width="360"><br><sub>RL learning-curve convergence</sub></td>
    <td align="center"><img src="results/sections/pomdp/pomdp_belief_entropy.png" width="360"><br><sub>POMDP belief entropy over time</sub></td>
  </tr>
</table>

---

## Repository Structure

```
stochastic-gpu-reliability-modeling/
├── src/
│   ├── core/config.py          # Canonical states, actions, transition priors, emissions
│   ├── models/                 # DTMC · CTMC · HMM · MDP · RL · POMDP · non-Markov
│   ├── pipeline/               # Data generation, orchestration, plotting, preprocessing
│   ├── main.py                 # Integrated quick/full experiment runner
│   ├── generate_assets.py      # Mandatory evidence bundle (plots + CSVs)
│   └── run_section.py          # Per-section runner (for demos / defense)
├── tests/                      # pytest suite for models & integration
├── notebooks/eda_real_data.ipynb
├── results/                    # Generated figures and summary metrics
├── report.tex / presentation.tex
└── requirements.txt
```

---

## Getting Started

### Installation

```bash
git clone <repository-url>
cd stochastic-gpu-reliability-modeling
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Run the full pipeline

```bash
# Lightweight sanity check
python -m src.main --mode quick --out results

# Heavier, defense-grade run
python -m src.main --mode full \
  --horizon-steps 600 --ct-hours 360 \
  --rl-episodes 900 --rl-max-steps 900 --td-eval-episodes 900 \
  --out results
```

Core outputs: `results/summary.csv`, `results/state_counts.png`, `results/ct_reliability.png`, `results/rl_returns.png`.

### Generate the mandatory evidence bundle

```bash
python -m src.generate_assets
# → results/mandatory_plots/  (key figures)
# → results/files/            (policy/value/Q tables and supporting CSVs)
```

### Run a single section

Useful for stepping through one method at a time during a presentation:

```bash
python -m src.run_section --section dtmc      # or: ctmc, hmm, mdp, rl, pomdp, non_markov, all
```

Section outputs are written under `results/sections/<section>/`.

### Tests

```bash
python -m pytest tests -q
```

| Test file | Covers |
|-----------|--------|
| [tests/test_dtmc_ctmc.py](tests/test_dtmc_ctmc.py) | Transition/generator validity, absorption behavior |
| [tests/test_hmm.py](tests/test_hmm.py) | Forward/Viterbi output shape & sanity |
| [tests/test_mdp_rl_pomdp.py](tests/test_mdp_rl_pomdp.py) | Value iteration, RL loop, normalized beliefs |

---

## Reference: Data Dictionary

The pipeline emits a consistent set of CSV artifacts. Columns are documented below for reproducibility and report integration.

### `data/simulated_raw/dt_trace_run_XX.csv`
`step`, `time_hours`, `state_idx`, `state`, `action_idx`, `action`, `next_state_idx`, `next_state`, `reward`, `temperature`, `ecc_count`, `xid_code`, `utilization`, `power_usage`, `retired_pages` — one discrete-time simulated step per row.

### `data/simulated_raw/ct_trace_run_XX.csv`
As above, indexed by `event_idx` with `time_hours` and `holding_hours` for continuous-time events.

### `data/simulated_processed/multi_run_summary.csv`
Per-run aggregates: `run_id`, `seed`, `horizon_steps`, `ct_horizon_hours`, `DTMC_MTTF_from_Healthy_steps`, `Mean_Q_learning_return`, `Mean_SARSA_return`, `Mean_R_learning_return`, `R_learning_rho`, `TD0_V_Healthy`, `TDlambda_V_Healthy`.

### `results/files/ctmc_state_probabilities.csv`
`time_hours` plus `p_Healthy`, `p_Degraded`, `p_MaintenanceRequired`, `p_FailedRecoverable`, `p_FailedPermanent` — state occupancy probabilities over the continuous-time grid.

### `results/files/hmm_forward_posterior.csv`
`post_<State>` columns — forward posterior probability of each hidden state per step.

### `results/files/hmm_true_vs_viterbi.csv`
`step`, `true_state_idx`, `viterbi_state_idx` — latent vs. decoded state path.

### `results/files/rl_returns_reference.csv`
`episode`, `q_learning_return`, `sarsa_return`, `r_learning_avg_reward`.

### MDP tables
- `mdp_policy_table.csv` — `state`, `action_idx`, `action_name` (optimal action per state)
- `mdp_value_function.csv` — `state`, `value` (optimal value function)
- `mdp_q_table.csv` — Q-value per action (rows) × state (columns)

### `results/files/non_markov_risk_multiplier.csv`
`step`, `risk_multiplier` — history-based risk inflation factor.

### Sensitivity grids
- `sensitivity_grid.csv` — `gamma`, `failure_scale`, `policy_score`, `expected_uptime`
- `sensitivity_policy_score_grid.csv` — policy score per `failure_scale` × discount factor (`0.85`–`0.98`)

**Generated folders:** `data/simulated_raw/`, `data/simulated_processed/`, `results/mandatory_plots/`, `results/files/`, `results/sections/`.

---

## Notes

- The codebase is designed for **pedagogical clarity and reproducibility**; every model shares the same state space and configuration.
- The simulated data generator is calibrated with assumptions consistent with published cluster-reliability patterns; the pipeline can also ingest real telemetry via `--dataset-path`.

## License

Released under the [MIT License](LICENSE).
