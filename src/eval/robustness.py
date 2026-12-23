"""Intervals that also count the choice of evaluation episodes, and a check that training beats trivial policies.

The intervals of `stats.py` resample training seeds only: every run is scored on the same evaluation episodes, so the
luck of drawing those episodes never shows. Here a configuration is a matrix [seeds, episodes] of one metric, seeds and
episodes are both treated as random samples, and the interval is mean +- t * sqrt(var_seeds / S + var_episodes / N).
"""
from typing import Mapping

import numpy as np
import pandas as pd
from scipy import stats as sps

from src.config import ProjectConfig
from src.eval.aggregate import main_runs
from src.eval.stats import diff_ci

TRIVIAL = ("slower", "ttc_rule")


def crossed_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean of a [seeds, episodes] matrix with its interval. One row (a baseline) leaves only the episode part."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    seeds, episodes = x.shape
    var = x.mean(axis=0).var(ddof=1) / episodes
    df = episodes - 1
    if seeds > 1:
        var += x.mean(axis=1).var(ddof=1) / seeds
        df = seeds - 1
    half = float(sps.t.ppf((1 + level) / 2, df) * np.sqrt(var))
    mean = float(x.mean())
    return mean, mean - half, mean + half


def crossed_diff(x: np.ndarray, y: np.ndarray, paired: bool, level: float = 0.95) -> tuple[float, float, float]:
    """mean(x) - mean(y) on the same episodes; `paired`: row i of both is the same training run."""
    x, y = np.atleast_2d(np.asarray(x, dtype=float)), np.atleast_2d(np.asarray(y, dtype=float))
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"the two sides need the same episodes, got {x.shape[1]} and {y.shape[1]}")
    if paired:
        return crossed_ci(x - y, level)
    parts = [(m.mean(axis=1).var(ddof=1) / len(m), len(m) - 1) for m in (x, y) if len(m) > 1]
    var_seeds = sum(v for v, _ in parts)
    episodes = x.shape[1]
    var = var_seeds + (x.mean(axis=0) - y.mean(axis=0)).var(ddof=1) / episodes
    if parts:   # Welch-Satterthwaite over the seed parts
        df = var_seeds ** 2 / sum(v ** 2 / k for v, k in parts) if var_seeds > 0 else min(k for _, k in parts)
    else:
        df = episodes - 1
    half = float(sps.t.ppf((1 + level) / 2, df) * np.sqrt(var))
    d = float(x.mean() - y.mean())
    return d, d - half, d + half


def matrix(evals: pd.DataFrame, metric: str = "crashed") -> np.ndarray:
    """[seeds, episodes] of one configuration at one test condition; refuses missing or repeated episodes."""
    t = evals.assign(_v=evals[metric].astype(float)).pivot(index="seed", columns="eval_seed", values="_v")
    if t.isna().any(axis=None):
        raise ValueError("the runs were not all evaluated on the same episodes")
    return t.to_numpy()


def _pick(evals: pd.DataFrame, algo: str, reward: str, density: str, shield: bool) -> pd.DataFrame:
    keep = (evals["algo"] == algo) & (evals["reward"] == reward)
    return evals[keep & (evals["test_density"] == density) & (evals["shield_test"] == shield)]


def comparisons(evals: pd.DataFrame) -> pd.DataFrame:
    """R1: the main collision comparisons, with the interval of `stats.diff_ci` beside the crossed one."""
    main = main_runs(evals)
    main = main[main["reward"].isin(("default", "A", "B", "C"))]
    base = evals[evals["kind"] == "baseline"]
    rows = []

    def add(name: str, x: np.ndarray, y: np.ndarray, paired: bool) -> None:
        d, lo, hi = crossed_diff(x, y, paired)
        row = {"comparison": name, "diff": d, "lo": lo, "hi": hi, "excludes_0": bool(lo > 0 or hi < 0)}
        if len(x) > 1 and len(y) > 1:
            _, blo, bhi = diff_ci(x.mean(axis=1), y.mean(axis=1), paired=paired)
            row.update({"bootstrap_lo": blo, "bootstrap_hi": bhi, "bootstrap_excludes_0": bool(blo > 0 or bhi < 0)})
        rows.append(row)

    for (algo, reward), g in main.groupby(["algo", "reward"], sort=True):
        for density in ("medium", "high"):
            on, off = _pick(g, algo, reward, density, True), _pick(g, algo, reward, density, False)
            if len(on) and len(off):
                add(f"{algo}/{reward} {density}: shield - none", matrix(on), matrix(off), True)
            rnd = _pick(base, "random", "default", density, True)
            if len(on) and len(rnd):
                add(f"{algo}/{reward} {density}: shielded - random with the same shield", matrix(on), matrix(rnd), False)
    for reward in ("default", "A", "B", "C"):
        d, p = (_pick(main, a, reward, "medium", False) for a in ("ddqn", "ppo"))
        if len(d) and len(p):
            add(f"{reward} medium: ddqn - ppo", matrix(d), matrix(p), False)
    return pd.DataFrame(rows)


def return_under(evals: pd.DataFrame, weight: float, cfg: ProjectConfig) -> pd.Series:
    """Episode return under reward C with collision weight -`weight`, from the stored return under C (affine01)."""
    w = cfg.rewards["C"].weights
    if cfg.rewards["C"].normalize != "affine01":
        raise ValueError("reward C is not normalised with affine01")
    others = sum(v for k, v in w.items() if v < 0 and k != "collision")
    hi = sum(v for v in w.values() if v > 0)
    lo_c, lo = others + w["collision"], others - weight
    raw = evals["return_C"] * (hi - lo_c) + lo_c * evals["steps"]
    raw = raw - (weight + w["collision"]) * evals["crashed"].astype(float)
    return (raw - lo * evals["steps"]) / (hi - lo)


def beats_trivial(evals: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """R2: does each agent score higher, under the very reward it was trained on, than always SLOWER and the TTC rule?"""
    at = evals[(evals["test_density"] == "medium") & ~evals["shield_test"]]
    main, base = main_runs(at), at[at["kind"] == "baseline"]
    rows = []
    for (algo, reward), g in main.groupby(["algo", "reward"], sort=True):
        if reward in ("default", "A", "B", "C"):
            score = {b: float(base[base["algo"] == b][f"return_{reward}"].mean()) for b in TRIVIAL}
        else:
            weight = abs(cfg.rewards[reward].weights["collision"])
            score = {b: float(return_under(base[base["algo"] == b], weight, cfg).mean()) for b in TRIVIAL}
        seeds = g.groupby("seed")["return_train"].mean()
        row: Mapping = {"algo": algo, "reward": reward, "agent": float(seeds.mean()), **score, "n_seeds": len(seeds)}
        rows.append({**row, **{f"seeds_above_{b}": int((seeds > score[b]).sum()) for b in TRIVIAL}})
    return pd.DataFrame(rows)
