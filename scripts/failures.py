"""List every crash episode with a suggested category; the user's own `category` column survives reruns."""
import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.eval.aggregate import load_eval

FAILURE_COLUMNS = ["subject", "kind", "algo", "reward", "test_density", "shield_test", "eval_seed", "steps",
                   "crash_partner", "crash_lane_change", "last_actions", "suggested", "category"]
KEYS = ["subject", "test_density", "shield_test", "eval_seed"]


def suggest_category(crash_partner: str, crash_lane_change: bool) -> str:
    if crash_lane_change:
        return "lane_change_conflict"
    if crash_partner == "front":
        return "rear_end_by_ego"
    if crash_partner == "rear":
        return "hit_from_behind"
    return "side_or_cut_in"


def build_failures(evals: pd.DataFrame, existing: pd.DataFrame | None = None) -> pd.DataFrame:
    if evals.empty:
        return pd.DataFrame(columns=FAILURE_COLUMNS)
    f = evals[evals["crashed"].astype(bool)].copy()
    f["crash_partner"] = f["crash_partner"].map(lambda p: p if isinstance(p, str) else "")
    f["crash_lane_change"] = f["crash_lane_change"].astype(bool)
    f["suggested"] = [suggest_category(p, c) for p, c in zip(f["crash_partner"], f["crash_lane_change"])]
    f = f.sort_values(KEYS).reset_index(drop=True)
    f["category"] = ""
    if existing is not None and not existing.empty:
        old = existing[KEYS + ["category"]].copy()
        old["shield_test"] = old["shield_test"].astype(bool)
        old["eval_seed"] = old["eval_seed"].astype(int)
        old["category"] = old["category"].map(lambda c: c if isinstance(c, str) else "")
        f = f.drop(columns="category").merge(old, on=KEYS, how="left")
        f["category"] = f["category"].fillna("")
    return f[FAILURE_COLUMNS]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--seed-set", default="final")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    path = Path(args.results) / args.scale / "failures.csv"
    existing = pd.read_csv(path, keep_default_na=False) if path.exists() else None
    table = build_failures(load_eval(Path(args.results), args.scale, args.seed_set), existing)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"{len(table)} crash episodes written to {path}; {int((table['category'] != '').sum())} already categorised")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
