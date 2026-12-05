"""Train every pending run of one or more experiments, a few processes at a time; finished runs are skipped."""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from src.config import ProjectConfig, RunSpec, expand_many, load_config
from src.train import config_matches, is_done, run_dir

STALE_HELP = ("finished with a different configuration: move them to results/{scale}/superseded/, together with "
              "their evaluation files in results/{scale}/eval/, or restore the configuration")


def run_parallel(commands: Sequence[tuple[str, list[str]]], jobs: int, log_dir: Path) -> dict[str, int]:
    """Run (name, argv) commands with at most `jobs` at once; each one's output goes to log_dir/<name>.log."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    queue, running, codes = list(commands), [], {}
    total, finished = len(queue), 0
    while queue or running:
        while queue and len(running) < max(1, jobs):
            name, argv = queue.pop(0)
            log = open(log_dir / f"{name}.log", "w", encoding="utf-8")
            running.append((name, subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT), log))
        still = []
        for name, proc, log in running:
            code = proc.poll()
            if code is None:
                still.append((name, proc, log))
                continue
            log.close()
            codes[name] = code
            finished += 1
            status = "ok" if code == 0 else f"FAILED (exit {code})"
            print(f"[{finished}/{total}] {name} {status}", flush=True)
        running = still
        if running:
            time.sleep(0.2)
    return codes


def pending_runs(cfg: ProjectConfig, exps: Sequence[str], scale: str, results_root: Path) -> list[RunSpec]:
    return [r for r in expand_many(cfg, exps, scale) if not is_done(run_dir(results_root, scale, r.run_id))]


def stale_runs(cfg: ProjectConfig, runs: Sequence[RunSpec], scale: str, results_root: Path) -> list[str]:
    out = []
    for r in runs:
        d = run_dir(results_root, scale, r.run_id)
        if is_done(d) and not config_matches(d, r, scale, cfg):
            out.append(r.run_id)
    return out


def report_stale(stale: Sequence[str], scale: str) -> None:
    for run_id in stale:
        print(f"STALE {run_id}")
    print(STALE_HELP.format(scale=scale), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--exp", nargs="+", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cfg, results = load_config(args.config_dir), Path(args.results)

    runs = expand_many(cfg, args.exp, args.scale)
    stale = stale_runs(cfg, runs, args.scale, results)
    if stale:
        report_stale(stale, args.scale)
        return 1
    pending = pending_runs(cfg, args.exp, args.scale, results)
    done = len(runs) - len(pending)
    if args.dry_run:
        for r in pending:
            print(r.run_id)
        print(f"{len(pending)} pending, {done} done")
        return 0

    commands = [(f"train__{r.run_id}", [sys.executable, "-m", "src.train", "--scale", args.scale, "--run-id",
                                         r.run_id, "--config-dir", args.config_dir, "--results", args.results])
                for r in pending]
    codes = run_parallel(commands, args.jobs, results / args.scale / "logs")
    failed = sorted(name for name, code in codes.items() if code != 0)
    if failed:
        print(f"FAILED {len(failed)} of {len(commands)} runs:")
        for name in failed:
            print(f"  {name}  (log: {results / args.scale / 'logs' / (name + '.log')})")
        return 1
    print(f"{len(commands)} runs trained, {done} were already done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
