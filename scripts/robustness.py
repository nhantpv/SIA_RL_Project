"""Write tables R1 (intervals that count the evaluation episodes) and R2 (agents against trivial policies)."""
import argparse
from pathlib import Path
from typing import Sequence

from src.config import load_config
from src.eval.aggregate import load_eval
from src.eval.robustness import beats_trivial, comparisons
from src.eval.tables import write_table


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--seed-set", default="final", choices=["final", "select"])
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--config-dir", default="configs")
    args = parser.parse_args(argv)
    evals = load_eval(Path(args.results), args.scale, args.seed_set)
    if evals.empty:
        print(f"no evaluations in {Path(args.results) / args.scale / 'eval' / args.seed_set}")
        return 1
    out = Path(args.out) / args.scale
    suffix = "" if args.seed_set == "final" else f"_{args.seed_set}"
    write_table(comparisons(evals), out, f"R1{suffix}")
    write_table(beats_trivial(evals, load_config(args.config_dir)), out, f"R2{suffix}")
    print(f"R1{suffix} and R2{suffix} written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
