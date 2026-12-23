"""Build every figure and table of the report from results/<scale>/ and say which ones could not be built yet."""
import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.config import ProjectConfig, load_config
from src.eval import figures as F
from src.eval import hypotheses as H
from src.eval import tables as T
from src.eval.aggregate import (commit_sets, load_curves, load_eval, load_run_meta, load_train_episodes,
                                per_run)
from src.eval.subject import curve_levels, stale_evaluations, unchecked_models

ITEMS = ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "T0", "T1", "T2", "T3", "T4", "T5", "T6", "H")
MEDIUM = "no main runs evaluated at test density medium without shield"
REASONS = {
    "F1": "no training curves of main runs with reward 'default'",
    "F2": MEDIUM,
    "F3": MEDIUM,
    "F4": "no main runs evaluated without shield",
    "F5": "no main runs with reward default, A or B evaluated",
    "F6": "no main runs evaluated with a test-time shield",
    "F7": "no hyper-parameter sweep runs (E5) evaluated",
    "F8": MEDIUM,
    "T0": "no evaluation on the 'select' seed set: run scripts.evaluate_matrix --seed-set select",
    "T1": MEDIUM,
    "T2": "no runs evaluated without shield",
    "T3": "no finished training runs",
    "T4": "failures.csv not found: run scripts.failures",
}


def _levels(results_root: Path, scale: str, cfg: ProjectConfig) -> dict[str, float]:
    """T3's levels, measured once for a results folder (a few minutes of simulation) and kept in it."""
    path = Path(results_root) / scale / "curve_levels.json"
    episodes = cfg.scales[scale].curve_episodes
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["curve_episodes"] == episodes:
            return stored["levels"]
    levels = curve_levels(cfg, scale)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"curve_episodes": episodes, "levels": levels}, indent=2), encoding="utf-8")
    return levels


def build_all(scale: str, cfg: ProjectConfig, results_root: Path, out_root: Path, seed_set: str = "final") -> dict:
    results_root, out = Path(results_root), Path(out_root) / scale
    out.mkdir(parents=True, exist_ok=True)
    stale = {s: stale_evaluations(scale, s, cfg, results_root) for s in dict.fromkeys((seed_set, "select"))}
    unchecked = {s: unchecked_models(scale, s, results_root) for s in stale}

    def fresh(s: str) -> pd.DataFrame:
        evals = load_eval(results_root, scale, s)
        return evals if evals.empty else evals[~evals["subject"].isin(stale[s])]

    runs = per_run(fresh(seed_set), cfg)
    select_runs = per_run(fresh("select"), cfg)
    run_meta, curves = load_run_meta(results_root, scale), load_curves(results_root, scale)
    produced, skipped = [], {}

    def record(name: str, df: pd.DataFrame, always: bool = False) -> None:
        if df.empty and not always:
            skipped[name] = REASONS[name]
        else:
            produced.append(name)

    record("F0", F.f0(out), always=True)
    record("F1", F.f1(curves, load_train_episodes(results_root, scale), out))
    for name, fn in (("F2", F.f2), ("F3", F.f3), ("F4", F.f4), ("F5", F.f5), ("F6", F.f6), ("F7", F.f7),
                     ("F8", F.f8)):
        record(name, fn(runs, cfg, out))

    failures_path = results_root / scale / "failures.csv"
    tables = {
        "T0": T.t0(runs, select_runs, cfg) if not select_runs.empty else pd.DataFrame(),
        "T1": T.t1(runs, cfg),
        "T2": T.t2(runs, cfg),
        "T3": T.t3(run_meta, runs, curves, cfg, _levels(results_root, scale, cfg) if not run_meta.empty else None),
        "T4": T.t4(pd.read_csv(failures_path)) if failures_path.exists() else None,
        "T5": T.t5(cfg),
        "T6": T.t6(cfg, run_meta),
    }
    for name, df in tables.items():
        if df is None or (df.empty and name != "T4"):
            skipped[name] = REASONS[name]
            continue
        T.write_table(df, out, name)
        if name == "T3" and df[["train_seconds", "infer_ms"]].isna().any(axis=None):
            skipped[name] = "incomplete: the TIMING runs are not trained or not evaluated"
            continue
        produced.append(name)

    hyp = {"H_verdicts": H.verdicts(runs, cfg), "H1a": H.h1a(runs, cfg), "H1b": H.h1b(runs, cfg),
           "H2": H.h2(runs, cfg), "H3a": H.h3a(runs, cfg), "H3b": H.h3b(runs, cfg), "Q4": H.q4(runs, cfg),
           "E4b": H.shield_training(runs, cfg), "E6": H.observations(runs, cfg)}
    for name, df in hyp.items():
        T.write_table(df, out, name)
    produced.append("H")

    manifest = {"produced": [i for i in ITEMS if i in produced],
                "skipped": {i: skipped[i] for i in ITEMS if i in skipped},
                "commits": commit_sets(results_root, scale, seed_set),
                "stale_evaluations": {s: names for s, names in stale.items() if names},
                "unchecked_models": {s: names for s, names in unchecked.items() if names}}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--seed-set", default="final")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args(argv)
    manifest = build_all(args.scale, load_config(args.config_dir), Path(args.results), Path(args.out), args.seed_set)
    print("produced: " + ", ".join(manifest["produced"]))
    for name, reason in manifest["skipped"].items():
        print(f"skipped {name}: {reason}")
    commits = manifest["commits"]
    print("train commits: " + (", ".join(commits["train"]) or "none"))
    print("eval commits: " + (", ".join(commits["eval"]) or "none"))
    mixed = len(commits["train"]) > 1 or len(commits["eval"]) > 1
    dirty = any(c.endswith("+dirty") for c in commits["train"] + commits["eval"])
    if mixed or dirty:
        print("WARNING: results come from more than one code version or from uncommitted code")
    for seed_set, names in manifest["stale_evaluations"].items():
        print(f"WARNING: left out {len(names)} stale evaluations on seed set {seed_set!r} (run "
              f"scripts.evaluate_matrix for instructions): {', '.join(names)}")
    for seed_set, names in manifest["unchecked_models"].items():
        print(f"NOTE: {len(names)} evaluations on seed set {seed_set!r} were checked on their configuration only, "
              f"because their run has no model.pt (model files are not kept in git)")
    return 1 if args.require_all and (manifest["skipped"] or manifest["stale_evaluations"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
