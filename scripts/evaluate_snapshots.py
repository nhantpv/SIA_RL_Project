"""Evaluate every snapshot and the final model of every finished run of some experiments; finished ones are kept."""
import argparse
import sys
from pathlib import Path
from typing import Sequence

from scripts.run_matrix import run_parallel
from src.config import ProjectConfig, expand_many, load_config
from src.eval.snapshot_eval import snapshot_eval_status
from src.train import is_done, run_dir


def snapshot_jobs(cfg: ProjectConfig, exps: Sequence[str], scale: str) -> list[tuple[str, int]]:
    """(run_id, step) for every run of the experiments and every snapshot step, then the last step."""
    sc = cfg.scales[scale]
    steps = [*sc.snapshot_steps, sc.total_steps]
    return [(run_id, step) for run_id in sorted(r.run_id for r in expand_many(cfg, exps, scale)) for step in steps]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--exp", nargs="+", required=True)
    parser.add_argument("--seed-set", default="calib", choices=["final", "select", "calib"])
    parser.add_argument("--density", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    cfg, results = load_config(args.config_dir), Path(args.results)

    jobs = snapshot_jobs(cfg, args.exp, args.scale)
    unfinished = sorted({r for r, _ in jobs if not is_done(run_dir(results, args.scale, r))})
    if unfinished:
        print("not finished training: " + ", ".join(unfinished))
        return 1
    status = {(r, s): snapshot_eval_status(r, s, args.scale, args.seed_set, args.density, args.episodes, results)
              for r, s in jobs}
    stale = [job for job, st in status.items() if st == "stale"]
    if stale:
        for r, s in stale:
            print(f"STALE {r} step {s}")
        print(f"{len(stale)} evaluations in results/{args.scale}/eval_snapshots/{args.seed_set}/{args.density}/ were "
              f"made with other weights or another episode count: move them (.csv and .json) away to redo them")
        return 1
    pending = [job for job, st in status.items() if st == "missing"]
    print(f"{len(pending)} pending, {len(jobs) - len(pending)} done", flush=True)
    commands = [(f"snap__{args.seed_set}__{r}__step{s}",
                 [sys.executable, "-m", "src.eval.snapshot_eval", "--scale", args.scale, "--run-id", r, "--step",
                  str(s), "--seed-set", args.seed_set, "--density", args.density, "--episodes", str(args.episodes),
                  "--config-dir", args.config_dir, "--results", args.results]) for r, s in pending]
    codes = run_parallel(commands, args.jobs, results / args.scale / "logs")
    failed = sorted(name for name, code in codes.items() if code != 0)
    if failed:
        print(f"FAILED {len(failed)} of {len(commands)} evaluations:")
        for name in failed:
            print(f"  {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
