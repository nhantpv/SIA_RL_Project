# Reward shaping or a safety shield? Double DQN and PPO on highway-v0

This project trains self-implemented Double DQN and PPO agents on `highway-v0` and asks where safety comes from:
from the reward the agent learns, or from a time-to-collision (TTC) shield that filters its actions.
The submitted report is a PDF titled "Whose safety is it?". `report/report.md` is an earlier version. It compares the
trained policies with a random one behind the shield on fewer episodes, so some numbers differ. Codes such as D4 in
`report/report.md` and in the configuration refer to the design log, a working note that is not part of this repository.

- This repository: <https://github.com/nhantpv/SIA_RL_Project>
- GPU training code: <https://github.com/nhantpv/highway_gpu>

## Demo video

https://github.com/user-attachments/assets/0893c24c-6e72-4041-9b1d-5494ebffe016

Six pairs of selected episodes (2 min 10 s, 2x real time): the driving styles of the two algorithms, their typical crashes,
and the same episode with and without the shield. The file is also in
[`media/highway_rl_demo.mp4`](media/highway_rl_demo.mp4).

## Setup

```bash
py -3.13 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Everything here runs on the CPU. The 149 `full` runs were trained on Kaggle GPUs with the separate
[`highway_gpu`](https://github.com/nhantpv/highway_gpu) repository (commit `231b76f`, recorded in the
results as `aca6942`; the commit messages were edited later, the files were not) and are evaluated here with the frozen
code (tag `v1.0-frozen`, commit `9dafcd0`). The two `TIMING` runs were trained here, on the CPU.

Trained models (`model.pt`) and the single-episode videos are not in git. Every figure and table can be rebuilt without them, from the
evaluation files in `results/full`; replaying an episode, recording a video or evaluating again needs the models.

## Tests

```bash
.venv/Scripts/python -m pytest                       # default suite (6 to 14 minutes)
.venv/Scripts/python -m pytest -m slow -v            # CartPole gate for both agents (12 minutes or more)
.venv/Scripts/python -m pytest -m "slow or not slow" # everything
```

## Layout

| File | Responsibility |
|---|---|
| `src/envs/ttc.py` | Leader and follower in a lane, gap, TTC |
| `src/envs/record.py` | Action constants and `StepRecord` |
| `src/envs/rewards.py` | Reward terms, weighting and normalisation, figures for table T5 |
| `src/envs/shield.py` | Shield rules S0 and S1 |
| `src/config.py` | Loads and checks the YAML files, `RunSpec`, expands experiments into runs |
| `src/envs/make_env.py` | `DrivingEnv`: shield, `env.step`, measurements, reward |
| `src/agents/baselines.py` | Random, always IDLE, always SLOWER, TTC rule |
| `src/agents/ddqn.py`, `src/agents/ppo.py` | The two algorithms |
| `src/eval/evaluate.py` | Evaluation episodes, one row per episode |
| `src/eval/subject.py` | Final evaluation of one subject (a trained run or a baseline) |
| `src/eval/snapshot_eval.py`, `scripts/evaluate_snapshots.py` | Evaluation of mid-training snapshots (pilot for the number of steps) |
| `src/eval/stats.py` | IQM, bootstrap, Wilson interval, comparisons |
| `src/eval/aggregate.py` | Reads `results/`, aggregates per run and per configuration |
| `src/eval/hypotheses.py` | Statistics and verdicts for H1a, H1b, H2, H3a, H3b (spec table K7) |
| `src/eval/tables.py`, `src/eval/figures.py` | Tables T0-T6, figures F0-F8 |
| `src/eval/robustness.py`, `scripts/robustness.py` | Post-hoc tables R1 (intervals that also count the evaluation episodes) and R2 (agents against trivial policies) |
| `src/train.py` | Training loop and training of one run |
| `src/provenance.py` | Git commit, uncommitted-changes flag, library versions |
| `src/record_video.py` | Replays one episode to MP4 |
| `scripts/inspect_env.py` | Saves the environment configuration and checks action semantics |
| `scripts/run_matrix.py`, `scripts/evaluate_matrix.py` | Parallel, resumable training and evaluation |
| `scripts/calibrate.py` | Measurements for decisions K1-K3 |
| `scripts/failures.py` | Table of crash episodes |
| `scripts/make_figures.py` | Builds every figure and table except R1 and R2 |
| `configs/{env,rewards,algos,experiments}.yaml` | Every number of the spec |
| `tests/helpers.py`, `tests/synth.py`, `tests/fixtures/configs/` | Hand-built scenes, a fake results tree, small configs for tests |
| `report/report.md` | Earlier version of the report, in English |
| `report/supplementary.py` | Numbers S1-S23 of the report that are in no table of `figures/full` |
| `report/shield_control/` | Episodes added to compare the trained policies with a random one behind the shield, and their scripts |

## One complete pass

Replace `<scale>` with `smoke`, `calib`, `calib_long`, `calib_T` or `full` (scales are defined in `configs/experiments.yaml`).

```bash
.venv/Scripts/python -m scripts.run_matrix --scale <scale> --exp E1 E2 E3b E4b E5 E6 --jobs 4
.venv/Scripts/python -m scripts.evaluate_matrix --scale <scale> --seed-set final --jobs 4
.venv/Scripts/python -m scripts.evaluate_matrix --scale <scale> --seed-set select --exp E1 --jobs 4
# the timing runs, with nothing else running on the machine (they give table T3)
.venv/Scripts/python -m scripts.run_matrix --scale <scale> --exp TIMING --jobs 1
.venv/Scripts/python -m scripts.evaluate_matrix --scale <scale> --seed-set final --exp TIMING --jobs 1
.venv/Scripts/python -m scripts.failures --scale <scale>
.venv/Scripts/python -m scripts.make_figures --scale <scale> --require-all
.venv/Scripts/python -m scripts.robustness --scale <scale>
.venv/Scripts/python -m scripts.robustness --scale <scale> --seed-set select
```

To rebuild only the figures and tables of the report from the results in this repository, run the last three commands
with `--scale full`, then `.venv/Scripts/python report/supplementary.py`.

Add `--dry-run` to `run_matrix` to list pending runs without training. Every command skips work that is already
done, so after an interruption you rerun the same command. Logs of each run are in `results/<scale>/logs/`.
Figures and tables go to `figures/<scale>/`, with `MANIFEST.json` listing what was produced, what was skipped and why,
and which code versions the results come from.

## Conventions

- **Run identity.** A run is named `algo__reward__density__shield_train__variant__obs__s<seed>`, for example
  `ddqn__C__medium__none__default__kinematics__s0`. Its directory is `results/<scale>/runs/<run_id>/` and holds
  `config.json`, `train_episodes.csv`, `curve.csv`, `model.pt`, `timing.json` and `DONE` once finished.
- **Five seed sets.** Training seeds are small integers (`seeds_main`, `seeds_sweep` per scale). Evaluation episodes
  use disjoint ranges: `final` from 1,000,000 (all reported numbers), `curve` from 2,000,000 (learning curves),
  `select` from 3,000,000 (choosing T0's headline configuration), `calib` from 4,000,000 (calibration only).
  The episodes in `report/shield_control/` use seeds from 5,000,000.
- **Caps.** Per-episode minimum TTC is capped at `TTC_CAP = 10` s and front gaps at `GAP_CAP = 200` m, so averages
  stay finite when no vehicle is ahead.
- **Units.** `collision_rate` is a fraction of episodes in [0, 1]. `near_rate_<t>`, `intervention_rate` and
  `int_rate_<reason>` are percentages of steps. `act_share_<ACTION>` is a fraction of steps. Speeds are in m/s,
  progress in m, `infer_ms` in milliseconds per decision.
- **Results are never overwritten.** A finished run is skipped. If the configuration a finished run used has
  changed, `run_matrix` and `evaluate_matrix` print a `STALE <run_id>` line and stop: move the run to
  `results/<scale>/superseded/`, together with its evaluation files in `results/<scale>/eval/`, or restore the
  configuration. Each evaluation records a fingerprint of the model file and of every configuration value it reads
  (densities, rewards, shield, TTC thresholds, number of episodes). If that no longer matches, or the run is gone,
  `evaluate_matrix` prints `STALE eval <subject>` and stops, and `make_figures` leaves the evaluation out with a
  warning. Model files (`*.pt`) are not kept in git: when a finished run has no `model.pt`, its evaluation is
  compared on its configuration only, and `make_figures` lists it under `unchecked_models` in `MANIFEST.json` and
  prints a `NOTE` line. `evaluate_matrix --force` moves the old evaluations of a seed set to
  `results/<scale>/superseded/eval_<seed_set>_<k>/` before evaluating again.
- **Code version.** Each `config.json` and each evaluation `.json` records `git_commit` (the last commit touching
  `src`, `scripts`, `configs` or `requirements.txt`) and `git_dirty`. `make_figures` warns when results mix code
  versions or come from uncommitted code.
  The history of this public repository leaves out some working notes, so its commit hashes differ from the ones
  recorded in the results. The code recorded as `9dafcd0` is the code at tag `v1.0-frozen`.

## Replaying an episode and recording video

```bash
# one episode, by evaluation seed
.venv/Scripts/python -m src.record_video --scale <scale> --subject <run_id or baseline__name> --test-density high --eval-seed 1000000
# every crash of that subject at that condition, or its best crash-free episode
.venv/Scripts/python -m src.record_video --scale <scale> --subject <run_id> --test-density high --crashes
.venv/Scripts/python -m src.record_video --scale <scale> --subject <run_id> --test-density high --shield --good
```

A replay rebuilds the episode exactly (same policy, traffic density, shield setting and seed) and prints a warning if
it differs from the evaluation file. Videos are written to `videos/<scale>/` as
`<subject>__<density>__shield<0|1>__seed<seed>.mp4`. Fill in the `category` column of `results/<scale>/failures.csv`
after watching the videos; rerunning `scripts.failures` keeps what you wrote.
