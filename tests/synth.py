"""Write a fake results/<scale>/ tree with the schema of train_run (Task 14) and evaluate_subject (Task 15)."""
import dataclasses
import json
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from src.agents.baselines import BASELINES
from src.config import ProjectConfig, RunSpec, expand_many
from src.envs.record import ACTION_NAMES, SHIELD_REASONS
from src.eval.evaluate import SCORING_REWARDS, episode_columns
from src.eval.subject import BASELINE_PREFIX, TEST_DENSITIES, eval_fingerprint, eval_path
from src.train import _compared_keys, run_dir

COMMIT = "a" * 40
STEPS = 40


def _episode(cfg: ProjectConfig, seed: int) -> dict:
    row = {"eval_seed": seed, "steps": STEPS, "crashed": False, "mean_speed": 25.0, "progress": 25.0 * STEPS,
           "mean_front_gap": 50.0, "min_ttc": 10.0}
    row.update({f"near_{t:g}": 0 for t in cfg.thresholds})
    row.update({"lane_changes": 0, "lane_reversals": 0})
    row.update({f"act_{name}": STEPS if name == "IDLE" else 0 for name in ACTION_NAMES})
    row["interventions"] = 0
    row.update({f"int_{r}": 0 for r in SHIELD_REASONS})
    row["return_train"] = 30.0
    for r in SCORING_REWARDS:
        row[f"return_{r}"], row[f"rps_{r}"] = 30.0, 30.0 / STEPS
    row.update({"infer_ms": 0.1, "crash_partner": "", "crash_lane_change": False, "last_actions": "IDLE>IDLE>IDLE"})
    return row


def _key(subject: str) -> dict:
    if subject.startswith(BASELINE_PREFIX):
        return {"kind": "baseline", "algo": subject[len(BASELINE_PREFIX):], "reward": "default", "density": "none",
                "shield_train": "none", "variant": "default", "obs": "kinematics", "seed": 0}
    run = RunSpec.from_run_id(subject)
    return {"kind": "run", "algo": run.algo, "reward": run.reward, "density": run.density,
            "shield_train": run.shield_train, "variant": run.variant, "obs": run.obs, "seed": run.seed}


def _write_run(root: Path, scale: str, cfg: ProjectConfig, run: RunSpec) -> None:
    d = run_dir(root, scale, run.run_id)
    d.mkdir(parents=True, exist_ok=True)
    sc = cfg.scales[scale]
    config = {"run_id": run.run_id, "run": dataclasses.asdict(run), "scale": scale, **_compared_keys(run, scale, cfg),
              "versions": {}, "git_commit": COMMIT, "git_dirty": False}
    (d / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    density = "medium" if run.density == "mixed" else run.density
    pd.DataFrame([{"episode": i, "step": STEPS * (i + 1), "ret": 30.0, "length": STEPS, "crashed": False,
                   "mean_speed": 25.0, "interventions": 0, "density": density} for i in range(10)]
                 ).to_csv(d / "train_episodes.csv", index=False)
    means = {k: float(v) for k, v in _episode(cfg, 0).items()
             if k != "eval_seed" and isinstance(v, (bool, int, float))}
    pd.DataFrame([{"step": round(k * sc.total_steps / sc.curve_points), **means}
                  for k in range(1, sc.curve_points + 1)]).to_csv(d / "curve.csv", index=False)
    (d / "timing.json").write_text(json.dumps({"train_seconds": 100.0, "eval_seconds": 10.0,
                                               "steps_per_second": sc.total_steps / 100.0}), encoding="utf-8")
    (d / "DONE").write_text("", encoding="utf-8")


def write_synthetic_results(root: Path, scale: str, cfg: ProjectConfig, exps: Sequence[str],
                            seed_sets: Sequence[str] = ("final", "select"), n_episodes: int = 4,
                            values: Callable[[dict], dict] | None = None) -> None:
    root = Path(root)
    runs = expand_many(cfg, exps, scale)
    for run in runs:
        _write_run(root, scale, cfg, run)
    subjects = [BASELINE_PREFIX + b for b in BASELINES] + [r.run_id for r in runs]
    for seed_set in seed_sets:
        seeds = cfg.eval_seeds(seed_set, n_episodes)
        for subject in subjects:
            rows = []
            for density in TEST_DENSITIES:
                for shield in (False, True):
                    over = values({**_key(subject), "test_density": density, "shield_test": shield}) if values else {}
                    for seed in seeds:
                        row = _episode(cfg, seed)
                        row.update(over)
                        if "interventions" in over:
                            row["int_lane_change_blocked"] = over["interventions"]
                        rows.append({"subject": subject, "test_density": density, "shield_test": shield, **row})
            path = eval_path(root, scale, seed_set, subject)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows, columns=["subject", "test_density", "shield_test", *episode_columns(cfg)]
                         ).to_csv(path, index=False)
            meta = {"subject": subject, "seed_set": seed_set, "n_episodes": n_episodes, "git_commit": COMMIT,
                    "git_dirty": False, "versions": {}, "fingerprint": eval_fingerprint(subject, scale, cfg, root)}
            path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
