"""Calibration measurements for K1-K3: density levels, vehicle trimming, shield variants and throughput."""
import argparse
import dataclasses
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.agents.baselines import BASELINES, make_baseline
from src.config import ProjectConfig, load_config
from src.envs.make_env import EnvSpec, make_env
from src.envs.record import SHIELD_REASONS
from src.eval.evaluate import evaluate
from src.eval.subject import TEST_DENSITIES, load_policy

SHIELD_BASELINES = ("random", "ttc_rule")


def reach_count(road, ego, horizon: float = 200.0) -> int:
    """Other vehicles whose longitudinal position is at most ego + horizon (those ego can still meet)."""
    limit = ego.position[0] + horizon
    return sum(1 for v in road.vehicles if v is not ego and v.position[0] <= limit)


class _ReachProbe:
    """Wraps a policy and records the largest reach_count seen before each action."""

    def __init__(self, policy):
        self.policy, self.max_reach = policy, 0

    def reset(self, seed: int) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset(seed)

    def __call__(self, obs, env) -> int:
        base = env.unwrapped
        self.max_reach = max(self.max_reach, reach_count(base.road, base.vehicle))
        return self.policy(obs, env)


def _level_overrides(density: float, count: int) -> dict:
    return {"vehicles_density": float(density), "vehicles_count": int(count)}


def density_table(cfg: ProjectConfig, levels: Sequence[tuple[float, int]], n_episodes: int) -> pd.DataFrame:
    seeds = cfg.eval_seeds("calib", n_episodes)
    near = f"near_{cfg.ttc_threshold:g}"
    rows = []
    for density, count in levels:
        for name in BASELINES:
            probe = _ReachProbe(make_baseline(name, cfg, seed=0))
            df = evaluate(probe, EnvSpec("medium", "default", False), cfg, seeds,
                          overrides=_level_overrides(density, count))
            rows.append({"vehicles_density": float(density), "vehicles_count": int(count), "baseline": name,
                         "episodes": len(df), "collision_rate": float(df["crashed"].mean()),
                         "mean_speed": float(df["mean_speed"].mean()),
                         "mean_front_gap": float(df["mean_front_gap"].mean()),
                         "min_ttc_q05": float(np.quantile(df["min_ttc"], 0.05)),
                         "min_ttc_q25": float(np.quantile(df["min_ttc"], 0.25)),
                         "min_ttc_q50": float(np.quantile(df["min_ttc"], 0.50)),
                         "near_rate": 100.0 * float(df[near].sum()) / float(df["steps"].sum()),
                         "max_reach": probe.max_reach})
    return pd.DataFrame(rows)


def _timed_evaluate(policy, spec: EnvSpec, cfg: ProjectConfig, seeds, overrides: dict) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    df = evaluate(policy, spec, cfg, seeds, overrides=overrides)
    return df, float(df["steps"].sum()) / (time.perf_counter() - start)


def trim_table(cfg: ProjectConfig, level: tuple[float, int], trimmed_count: int, n_episodes: int,
               subjects: Sequence[str] = ("baseline__ttc_rule", "baseline__random"), scale: str = "calib",
               results_root: Path = Path("results")) -> pd.DataFrame:
    seeds = cfg.eval_seeds("calib", n_episodes)
    density, count = level
    rows = []
    for subject in subjects:
        policy, reward, obs = load_policy(subject, scale, cfg, results_root)
        spec = EnvSpec("medium", reward, False, obs)
        full, sps_full = _timed_evaluate(policy, spec, cfg, seeds, _level_overrides(density, count))
        trimmed, sps_trimmed = _timed_evaluate(policy, spec, cfg, seeds, _level_overrides(density, trimmed_count))
        rows.append({"vehicles_density": float(density), "vehicles_count": int(count),
                     "trimmed_count": int(trimmed_count), "subject": subject, "episodes": len(full),
                     "same_crash": float((full["crashed"] == trimmed["crashed"]).mean()),
                     "same_steps": float((full["steps"] == trimmed["steps"]).mean()),
                     "max_abs_speed_diff": float((full["mean_speed"] - trimmed["mean_speed"]).abs().max()),
                     "max_abs_progress_diff": float((full["progress"] - trimmed["progress"]).abs().max()),
                     "sps_full": sps_full, "sps_trimmed": sps_trimmed})
    return pd.DataFrame(rows)


def shield_table(cfg: ProjectConfig, variants: Sequence[str], n_episodes: int) -> pd.DataFrame:
    seeds = cfg.eval_seeds("calib", n_episodes)
    rows = []
    for variant in ["off", *variants]:
        vcfg = cfg if variant == "off" else dataclasses.replace(cfg, shield=dataclasses.replace(cfg.shield,
                                                                                                 variant=variant))
        for name in SHIELD_BASELINES:
            for density in TEST_DENSITIES:
                df = evaluate(make_baseline(name, vcfg, seed=0), EnvSpec(density, "default", variant != "off"),
                              vcfg, seeds)
                steps = float(df["steps"].sum())
                row = {"variant": variant, "ttc_threshold": vcfg.shield.ttc_threshold,
                       "ttc_emergency": vcfg.shield.ttc_emergency, "min_gap": vcfg.shield.min_gap,
                       "thw_faster": vcfg.shield.thw_faster, "thw_emergency": vcfg.shield.thw_emergency,
                       "baseline": name, "density": density, "episodes": len(df),
                       "collision_rate": float(df["crashed"].mean()), "mean_speed": float(df["mean_speed"].mean()),
                       "intervention_rate": 100.0 * float(df["interventions"].sum()) / steps}
                row.update({f"int_{r}": 100.0 * float(df[f"int_{r}"].sum()) / steps for r in SHIELD_REASONS})
                rows.append(row)
    return pd.DataFrame(rows)


def throughput_table(jobs_list: Sequence[int], steps: int, config_dir: str = "configs") -> pd.DataFrame:
    rows = []
    for jobs in jobs_list:
        argv = [sys.executable, "-m", "scripts.calibrate", "_worker", "--steps", str(steps), "--config-dir", config_dir]
        procs = [subprocess.Popen(argv, stdout=subprocess.PIPE, text=True) for _ in range(jobs)]
        rates = []
        for proc in procs:
            out, _ = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(f"throughput worker failed with exit code {proc.returncode}")
            rates.append(float(out.strip().splitlines()[-1]))
        rows.append({"jobs": int(jobs), "steps_per_second_each": float(np.mean(rates)),
                     "steps_per_second_total": float(np.sum(rates))})
    return pd.DataFrame(rows)


def _worker(steps: int, cfg: ProjectConfig) -> float:
    env = make_env(EnvSpec("medium", "default", False), cfg)
    policy = make_baseline("random", cfg, seed=0)
    seed = cfg.eval_seeds("calib", 1)[0]
    policy.reset(seed)
    obs, _ = env.reset(seed=seed)
    start = time.perf_counter()
    for _ in range(steps):
        obs, _, terminated, truncated, _ = env.step(policy(obs, env))
        if terminated or truncated:
            obs, _ = env.reset()
    rate = steps / (time.perf_counter() - start)
    env.close()
    return rate


def _level(text: str) -> tuple[float, int]:
    density, count = text.split(":")
    return float(density), int(count)


def _append(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def main(argv: Sequence[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config-dir", default="configs")
    common.add_argument("--out", default="results/calib/measure")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("density", parents=[common])
    p.add_argument("--levels", nargs="+", type=_level, required=True)
    p.add_argument("--episodes", type=int, default=50)

    p = sub.add_parser("trim", parents=[common])
    p.add_argument("--level", type=_level, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--subjects", nargs="+", default=["baseline__ttc_rule", "baseline__random"])
    p.add_argument("--scale", default="calib")
    p.add_argument("--results", default="results")

    p = sub.add_parser("shield", parents=[common])
    p.add_argument("--variants", nargs="+", default=["S0", "S1"])
    p.add_argument("--ttc-threshold", type=float)
    p.add_argument("--ttc-emergency", type=float)
    p.add_argument("--min-gap", type=float)
    p.add_argument("--episodes", type=int, default=50)

    p = sub.add_parser("throughput", parents=[common])
    p.add_argument("--jobs", nargs="+", type=int, default=[1, 4, 6, 8])
    p.add_argument("--steps", type=int, default=2000)

    p = sub.add_parser("_worker", parents=[common])
    p.add_argument("--steps", type=int, required=True)

    args = parser.parse_args(argv)
    cfg = load_config(args.config_dir)
    if args.command == "_worker":
        print(_worker(args.steps, cfg))
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "density":
        density_table(cfg, args.levels, args.episodes).to_csv(out / "k1_density.csv", index=False)
    elif args.command == "trim":
        _append(trim_table(cfg, args.level, args.count, args.episodes, args.subjects, args.scale, Path(args.results)),
                out / "k1_trim.csv")
    elif args.command == "shield":
        threshold = cfg.ttc_threshold if args.ttc_threshold is None else args.ttc_threshold
        shield = dataclasses.replace(
            cfg.shield, ttc_threshold=threshold,
            ttc_emergency=cfg.shield.ttc_emergency if args.ttc_emergency is None else args.ttc_emergency,
            min_gap=cfg.shield.min_gap if args.min_gap is None else args.min_gap)
        cfg = dataclasses.replace(cfg, shield=shield, ttc_threshold=threshold)
        _append(shield_table(cfg, args.variants, args.episodes), out / "k2_shield.csv")
    else:
        throughput_table(args.jobs, args.steps, args.config_dir).to_csv(out / "k3_throughput.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
