# Episodes added for the shield control

The report compares the trained policies with a random policy behind the same shield. The stored evaluation has only 50
episodes per seed set, too few for this comparison, so these episodes were added after the main results were known.
They give Table 4, the 600-episode rates of Section 6.2 and, at medium and high density, the dashed lines of Figure 1
in the submitted report.

## Rebuild the numbers

From the root of the project, without the trained models:

```bash
.venv/Scripts/python report/shield_control/scripts/compare.py results/full/eval
```

It prints, for each density, the collision rate, speed and distance of every policy on the same 200 episodes (50 `final`,
50 `select` and 100 added ones), its difference from the random policy with the stricter interval of Appendix B, and the
rates of the simple policies over 600 episodes. With `--all-terms`, the intervals use more degrees of freedom and are
narrower.

## Data

One row per episode, with the columns of `results/full/eval` except `return_train` and `infer_ms`, which were not
measured. Three columns have other names and come last: `run` for `subject` (the run name, or `random`, `idle` or
`slower` without the prefix `baseline__`), `density` for `test_density` and `shield` for `shield_test`. Evaluation
seeds start at 5,000,000, apart from the five seed sets of the project.

| File (`medium` and `high`) | Policy | Episodes per density |
|---|---|---|
| `random_shield_*.csv` | random actions, shield on | 500 |
| `idle_shield_*.csv` | always IDLE, shield on | 500 |
| `slower_*.csv` | always SLOWER, shield off (the shield never changes this action) | 500 |
| `ddqn_shield_*.csv`, `ppo_shield_*.csv` | the 40 trained runs of the main comparison, shield on | 100 per run |

## Run the episodes again

The episodes were run on Linux, on the CPU, with the batched simulator of
[`highway_gpu`](https://github.com/nhantpv/highway_gpu) in exact mode. The simulator first reproduced 100 of 100 stored
episodes (same length, same outcome). `scripts/simulate.py` runs them again; `--help` shows its options. It needs that
repository and, for the trained policies, the `model.pt` files, which are not in git.
