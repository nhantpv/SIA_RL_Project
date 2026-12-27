"""Rebuild the numbers of the table "What training adds once the shield is on".

From the root of the project:

    python report/shield_control/scripts/compare.py results/full/eval

With --all-terms, the episode term also counts for the degrees of freedom and the intervals are narrower.

For each density, the same 200 episodes are used for every policy:
50 of the reported results (final), 50 selection episodes (select) and
100 new ones (seeds 5,000,000 to 5,000,099, in data/).
Interval: d +/- t * sqrt(s2_run/S + s2_episode/N), Appendix B of the report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent.parent / "data"
EVAL = Path(sys.argv[1])
ALL_TERMS = "--all-terms" in sys.argv
REWARDS = ["default", "A", "B", "C"]
METRICS = ["crashed", "mean_speed", "progress"]


def stored(name, density):
    d = pd.concat([pd.read_csv(EVAL / s / f"{name}.csv") for s in ("final", "select")])
    d = d[(d.test_density == density) & d.shield_test]
    return d.set_index("eval_seed")[METRICS].astype(float)


def baseline(name, density, first=100):
    file = f"slower_{density}.csv" if name == "slower" else f"{name}_shield_{density}.csv"
    new = pd.read_csv(HERE / file).set_index("eval_seed")[METRICS].astype(float)
    return pd.concat([stored(f"baseline__{name}", density), new.sort_index().iloc[:first]])


def learned(algo, reward, density):
    """crash, speed and distance as arrays (runs, episodes)"""
    new = pd.read_csv(HERE / f"{algo}_shield_{density}.csv")
    runs = []
    for s in range(5):
        rid = f"{algo}__{reward}__medium__none__default__kinematics__s{s}"
        n = new[new.run == rid].set_index("eval_seed")[METRICS].astype(float).sort_index()
        assert len(n) == 100, (rid, len(n))
        runs.append(pd.concat([stored(rid, density), n]))
    index = runs[0].index
    assert all(r.index.equals(index) for r in runs) and index.is_unique
    return index, np.stack([r.values for r in runs])


def interval(groups, reference):
    """groups: list of (runs, episodes) arrays; reference: (episodes,)"""
    k, (s, n) = len(groups), groups[0].shape
    diff = np.mean([g.mean(0) for g in groups], 0) - reference
    runs = [g.mean(1).var(ddof=1) / s / k**2 for g in groups]
    episodes = diff.var(ddof=1) / n
    var = sum(runs) + episodes
    if ALL_TERMS:  # less strict: the episode term also counts for the degrees of freedom
        df = var**2 / (sum(v**2 for v in runs) / (s - 1) + episodes**2 / (n - 1))
    else:          # as in the report: Welch-Satterthwaite over the run terms only
        df = sum(runs) ** 2 / (sum(v**2 for v in runs) / (s - 1))
    half = stats.t.ppf(0.975, df) * np.sqrt(var)
    return diff.mean(), diff.mean() - half, diff.mean() + half


for density in ("medium", "high"):
    print(f"\n== {density} density, shield on ==")
    for name in ("random", "idle", "slower"):
        b = baseline(name, density)
        a = baseline(name, density, 500)
        ci = stats.binomtest(int(a.crashed.sum()), len(a)).proportion_ci(method="wilson")
        print(f"{name:14s} {100*b.crashed.mean():5.1f} %  {b.mean_speed.mean():.1f} m/s  {b.progress.mean():.0f} m"
              f"   | {len(a)} episodes: {100*a.crashed.mean():.1f} % [{100*ci.low:.1f}; {100*ci.high:.1f}]")
    rand = baseline("random", density)
    pooled = []
    for algo in ("ddqn", "ppo"):
        groups = []
        for reward in REWARDS:
            index, x = learned(algo, reward, density)
            ref = rand.crashed.loc[index].values
            groups.append(x[:, :, 0])
            d, lo, hi = interval(groups[-1:], ref)
            print(f"{algo:5s}{reward:9s} {100*x[:,:,0].mean():5.1f} %  {x[:,:,1].mean():.1f} m/s  {x[:,:,2].mean():.0f} m"
                  f"   | minus random: {100*d:+.1f} [{100*lo:+.1f}; {100*hi:+.1f}]")
        d, lo, hi = interval(groups, ref)
        print(f"{algo:5s}all four   minus random: {100*d:+.1f} [{100*lo:+.1f}; {100*hi:+.1f}]")
        pooled += groups
    d, lo, hi = interval(pooled, ref)
    print(f"all eight      minus random: {100*d:+.1f} [{100*lo:+.1f}; {100*hi:+.1f}]")
