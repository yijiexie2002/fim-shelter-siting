"""Command line entry point. No file writes unless explicitly requested."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np

from . import Case, DESIGN_SEEDS, audit_coverage, solve
from .demo import synthetic


def main():
    parser = argparse.ArgumentParser(description="Enumerate minimum FIM shelter additions")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", type=int, choices=(6, 65), help="synthetic candidate count")
    source.add_argument("--input", type=Path, help="project-supplied NPZ")
    parser.add_argument("--mode", choices=("screened", "exhaustive", "coverage", "enum-coverage"),
                        default="screened")
    parser.add_argument("--backend", choices=("numpy", "cpp"), default="numpy")
    parser.add_argument("--max-add", type=int, required=True)
    parser.add_argument("--limit-m", type=float, default=2500.)
    parser.add_argument("--seeds", type=int, nargs="+", default=DESIGN_SEEDS)
    parser.add_argument("--save-demo", type=Path, help="save a synthetic .npz input")
    parser.add_argument("--output", type=Path, help="write full per-layout JSON")
    args = parser.parse_args()
    if args.save_demo and (not args.demo or args.save_demo.suffix != ".npz"):
        parser.error("--save-demo requires --demo and a .npz path")
    if args.output and args.output.suffix != ".json":
        parser.error("--output requires a .json path")
    if args.input and args.output and args.input.resolve() == args.output.resolve():
        parser.error("input and output paths must differ")
    try:
        case = synthetic(args.demo) if args.demo else Case.load(args.input)
        if args.save_demo:
            case.save(args.save_demo)
        if args.mode == "coverage":
            result = {"mode": "coverage", "max_walk_m": args.limit_m,
                      "levels": audit_coverage(case, args.max_add, args.limit_m)}
        else:
            result = solve(case, mode=args.mode, max_add=args.max_add,
                           max_walk_m=args.limit_m, seeds=args.seeds,
                           include_runs=bool(args.output), backend=args.backend)
        result["source"] = "synthetic" if args.demo else "user_input"
        result["python"] = platform.python_version()
        result["numpy"] = np.__version__
        if args.output:
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                              allow_nan=False) + "\n", encoding="utf-8")
        short = {k: v for k, v in result.items() if k not in ("evaluated", "existing")}
        print(json.dumps(short, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
