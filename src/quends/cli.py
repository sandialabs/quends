"""Minimal command-line interface for QUENDS.

Currently supports reporting the version and loading + summarizing a single
variable from a data file. Extend the subcommands as the package grows.

Usage
-----
    python -m quends --version
    python -m quends summary <file> <variable>
    python -m quends steady-state <file> <variable> [--method suffix|dp|terminal_dp|mser]
"""

import argparse
import sys

from . import __version__


def _cmd_summary(args: argparse.Namespace) -> int:
    from .preprocessing.csv import from_csv
    from .preprocessing.netcdf import from_netcdf

    loader = from_netcdf if args.file.endswith(".nc") else from_csv
    ds = loader(args.file, args.variable)
    df = ds.data
    print(f"file      : {args.file}")
    print(f"variable  : {args.variable}")
    print(f"columns   : {list(df.columns)}")
    print(f"n_samples : {len(df)}")
    if "time" in df.columns and len(df):
        print(f"time range: {df['time'].iloc[0]} -> {df['time'].iloc[-1]}")
    return 0


def _parse_checks(items):
    """``["slope=0.5", "min_ess=50"]`` -> ``{"slope": 0.5, "min_ess": 50.0}``."""
    checks = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--check expects name=value, got {item!r}")
        name, value = item.split("=", 1)
        checks[name.strip()] = float(value)
    return checks or None


def _cmd_steady_state(args: argparse.Namespace) -> int:
    from .preprocessing.csv import from_csv
    from .preprocessing.netcdf import from_netcdf
    from .steady_state import result_to_json

    loader = from_netcdf if args.file.endswith(".nc") else from_csv
    ds = loader(args.file, args.variable)
    kwargs = {}
    if args.min_index is not None:
        kwargs["min_index"] = args.min_index
    if args.method == "suffix":
        kwargs["objective"] = args.objective
        if args.n_blocks is not None:
            kwargs["n_blocks"] = args.n_blocks
        elif args.block_width is not None:
            kwargs["block_width"] = args.block_width
    elif args.method == "dp":
        kwargs["cost"] = args.cost
        kwargs["penalty"] = args.penalty
        kwargs["max_segments"] = args.max_segments
    elif args.method == "terminal_dp":
        kwargs["penalty"] = args.penalty
        kwargs["max_transient_segments"] = args.max_segments
    elif args.method == "mser":
        if args.block_width is not None:
            kwargs["batch_size"] = args.block_width
    if args.tau_max_iter is not None:
        kwargs["tau_max_iter"] = args.tau_max_iter
    if args.step is not None and args.method != "mser":
        kwargs["step"] = args.step
    result = ds.detect_steady_state(
        args.variable, method=args.method, checks=_parse_checks(args.check), **kwargs
    )
    print(f"file           : {args.file}")
    print(f"variable       : {args.variable}")
    print(f"method         : {result.method}")
    print(f"status         : {result.status}")
    print(f"candidate_index: {result.candidate_index}")
    print(f"candidate_time : {result.candidate_time}")
    print(f"start_index    : {result.start_index}")
    print(f"n / discarded  : {result.n} / {result.n_discarded}")
    if result.validation is not None:
        print(
            f"accepted       : {result.accepted}  failed_checks={result.validation.failed_checks}"
        )
    if args.json:
        result_to_json(result, args.json, include_curves=args.include_curves)
        print(f"json           : {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quends", description="QUENDS command-line interface."
    )
    parser.add_argument("--version", action="version", version=f"quends {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_summary = sub.add_parser("summary", help="Load one variable and print a summary.")
    p_summary.add_argument("file", help="Path to a .csv or .nc data file.")
    p_summary.add_argument("variable", help="Variable/column name to load.")
    p_summary.set_defaults(func=_cmd_summary)

    p_ss = sub.add_parser(
        "steady-state",
        help="Locate the steady-state start of one variable (quends.steady_state).",
    )
    p_ss.add_argument("file", help="Path to a .csv or .nc data file.")
    p_ss.add_argument("variable", help="Variable/column name to analyse.")
    p_ss.add_argument(
        "--method", default="suffix", choices=["suffix", "dp", "terminal_dp", "mser"]
    )
    p_ss.add_argument(
        "--objective", default="core4_acf", help="Suffix objective preset (suffix)."
    )
    p_ss.add_argument(
        "--n-blocks",
        type=int,
        default=None,
        help="Fixed number of blocks per suffix (suffix).",
    )
    p_ss.add_argument(
        "--block-width",
        type=int,
        default=None,
        help="Fixed block width (suffix) or batch size (mser). Default: auto = round(tau_int).",
    )
    p_ss.add_argument("--cost", default="gaussian", help="Segment cost (dp).")
    p_ss.add_argument(
        "--penalty",
        default="bic",
        choices=["none", "bic", "bic_effective", "bic_tau", "mdl"],
    )
    p_ss.add_argument(
        "--max-segments",
        type=int,
        default=5,
        help="Max segments (dp) / transient segments (terminal_dp).",
    )
    p_ss.add_argument(
        "--min-index",
        type=int,
        default=None,
        help="Explicit lower bound on the start index (default: none, index 0 is admissible).",
    )
    p_ss.add_argument(
        "--tau-max-iter",
        type=int,
        default=None,
        help="Max detection runs when refining tau_int on the detected steady segment (1 = tail estimate only).",
    )
    p_ss.add_argument("--step", type=int, default=None, help="Candidate-grid thinning.")
    p_ss.add_argument(
        "--check",
        action="append",
        metavar="NAME=VALUE",
        help="Validation threshold, repeatable (e.g. --check slope=0.5 --check min_ess=50).",
    )
    p_ss.add_argument(
        "--json", default=None, help="Write the result to this JSON file."
    )
    p_ss.add_argument(
        "--include-curves",
        action="store_true",
        help="Include objective curves in the JSON.",
    )
    p_ss.set_defaults(func=_cmd_steady_state)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
