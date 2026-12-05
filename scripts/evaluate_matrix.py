"""Evaluate the four baselines and every finished run on one seed set; finished evaluations are skipped."""
import argparse
import shutil
import sys
from pathlib import Path
from typing import Sequence

from scripts.run_matrix import report_stale, run_parallel, stale_runs
from src.config import ProjectConfig, RunSpec, expand_many, load_config
from src.eval.subject import BASELINE_PREFIX, baseline_subjects, eval_path, stale_evaluations
from src.train import is_done

STALE_EVAL_HELP = ("made with a different model or configuration, or their run is gone: move their .csv and .json "
                   "from results/{scale}/eval/{seed_set}/ to results/{scale}/superseded/, or rerun with --force to "
                   "supersede every evaluation of this seed set")


def subjects(cfg: ProjectConfig, scale: str, results_root: Path, exps: Sequence[str] | None = None) -> list[str]:
    runs_dir = Path(results_root) / scale / "runs"
    done = sorted(d.name for d in runs_dir.iterdir() if is_done(d)) if runs_dir.is_dir() else []
    if exps:
        wanted = {r.run_id for r in expand_many(cfg, exps, scale)}
        done = [name for name in done if name in wanted]
    return baseline_subjects() + done


def _supersede(results_root: Path, scale: str, seed_set: str) -> None:
    src = Path(results_root) / scale / "eval" / seed_set
    if not src.exists():
        return
    k = 1
    while (Path(results_root) / scale / "superseded" / f"eval_{seed_set}_{k}").exists():
        k += 1
    dst = Path(results_root) / scale / "superseded" / f"eval_{seed_set}_{k}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    print(f"moved {src} to {dst}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--seed-set", default="final", choices=["final", "select", "calib"])
    parser.add_argument("--exp", nargs="*")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    cfg, results = load_config(args.config_dir), Path(args.results)

    names = subjects(cfg, args.scale, results, args.exp)
    runs = [RunSpec.from_run_id(n) for n in names if not n.startswith(BASELINE_PREFIX)]
    stale = stale_runs(cfg, runs, args.scale, results)
    if stale:
        report_stale(stale, args.scale)
        return 1
    if args.force:
        _supersede(results, args.scale, args.seed_set)
    stale_evals = stale_evaluations(args.scale, args.seed_set, cfg, results)
    if stale_evals:
        for name in stale_evals:
            print(f"STALE eval {name}")
        print(f"{len(stale_evals)} evaluations " + STALE_EVAL_HELP.format(scale=args.scale, seed_set=args.seed_set))
        return 1

    pending = [n for n in names if not eval_path(results, args.scale, args.seed_set, n).with_suffix(".json").exists()]
    print(f"{len(pending)} pending, {len(names) - len(pending)} done", flush=True)
    commands = [(f"eval__{args.seed_set}__{n}",
                 [sys.executable, "-m", "src.eval.subject", "--scale", args.scale, "--subject", n, "--seed-set",
                  args.seed_set, "--config-dir", args.config_dir, "--results", args.results]) for n in pending]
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
