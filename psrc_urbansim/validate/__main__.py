"""Command line for reference runs: python -E -m psrc_urbansim.validate --help"""
import argparse
import sys
from pathlib import Path


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="psrc_urbansim.validate", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="simulate and store a reference or candidate run")
    run.add_argument("out_dir", type=Path)
    run.add_argument("-c", "--configs_dir", type=Path, default=Path("configs"))
    run.add_argument("--years", type=int, default=5)
    run.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    run.add_argument("--store", type=Path, help="base-year file to use instead of the one in settings")
    run.add_argument("--parallel", type=int, default=1, help="seeds to run at once")

    compare = commands.add_parser("compare", help="compare a candidate run with a reference run")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--exact", action="store_true",
                         help="require identical output tables, for changes that must not alter results")
    compare.add_argument("--allow-different-inputs", action="store_true",
                         help="compare anyway, to see the effect of new input data")

    inputs = commands.add_parser("diff-inputs", help="list tables that differ between two base-year files")
    inputs.add_argument("old", type=Path)
    inputs.add_argument("new", type=Path)

    subset = commands.add_parser("subset", help="cut a small base-year file for quick runs")
    subset.add_argument("store", type=Path)
    subset.add_argument("out_dir", type=Path)
    subset.add_argument("--share", type=float, default=0.05, help="share of FAZes to keep")
    return parser.parse_args(argv)


def compare(args):
    from psrc_urbansim.validate import compare as cmp

    reference, candidate = cmp.load_run(args.reference), cmp.load_run(args.candidate)
    changed = cmp.check_comparable(reference, candidate, args.allow_different_inputs)
    if changed:
        print("WARNING: input data differs in:\n  " + "\n  ".join(changed))
    if reference["configs"] != candidate["configs"]:
        files = {k for k, _ in set(reference["configs"].items()) ^ set(candidate["configs"].items())}
        print("Note: config files differ:", ", ".join(sorted(files)))

    if args.exact:
        seeds = sorted(set(reference["seeds"]) & set(candidate["seeds"]))
        if not seeds:
            raise cmp.NotComparable("An exact comparison needs a seed that both runs used")
        lines = cmp.compare_exact(args.reference, args.candidate, seeds)
        print("\n".join(lines) if lines else f"IDENTICAL for seeds {seeds}")
        return 1 if lines else 0

    if len(reference["seeds"]) < 2:
        print("WARNING: the reference has one seed, so random variation is unknown and only "
              "the minimum tolerances apply. Expect false alarms.")
    result = cmp.compare_statistical(cmp.load_summaries(args.reference, reference["seeds"]),
                                     cmp.load_summaries(args.candidate, candidate["seeds"]))
    report = args.candidate / f"comparison_with_{args.reference.resolve().name}.csv"
    result.to_csv(report, index=False)
    failed = result[~result.ok].copy()
    print(f"{len(result) - len(failed)} of {len(result)} checks within tolerance. Report: {report}")
    if len(failed):
        failed["excess"] = failed.difference / failed.tolerance
        print(failed.sort_values("excess", ascending=False).head(25).drop(columns="ok").to_string(index=False))
    return 1 if len(failed) else 0


def main(argv=None):
    args = parse_args(argv)
    if args.command == "compare":
        from psrc_urbansim.validate.compare import NotComparable
        try:
            return compare(args)
        except NotComparable as error:
            print(f"NOT COMPARABLE: {error}")
            return 2
    if args.command == "run":
        from psrc_urbansim.validate.reference import create_run
        print("Finished:", create_run(args.configs_dir, args.out_dir, args.seeds, args.years,
                                      args.store, args.parallel))
    elif args.command == "diff-inputs":
        from psrc_urbansim.validate.fingerprint import diff_hashes, hash_store
        lines = diff_hashes(hash_store(args.old), hash_store(args.new))
        print("\n".join(lines) if lines else "No differences")
        return 1 if lines else 0
    elif args.command == "subset":
        from psrc_urbansim.validate.subset import create_subset
        print("Created:", create_subset(args.store, args.out_dir, args.share))
    return 0


if __name__ == "__main__":
    sys.exit(main())
