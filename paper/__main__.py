"""Run from the root of a source checkout."""

import argparse
import os
from pathlib import Path

from . import ROOT


def main():
    parser = argparse.ArgumentParser(description="Reproduce the BB dual-rail study")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("example", help="Route the Gross code using the Fig. 10 selection rule")
    for name, help_text in [
        ("plot", "Render Figs. 8–14 from the numerical tables"),
        ("verify", "Recompute reference results without a new campaign"),
        ("sample", "Run independent BP+OSD samples from the archived circuits"),
    ]:
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--out", type=Path, required=True, help="New output directory")
        if name != "plot":
            cmd.add_argument("--workers", type=int, default=2)
        if name == "verify":
            cmd.add_argument(
                "--replay-decoder", action="store_true", help="Also check the six decoder fixtures"
            )
        if name == "sample":
            cmd.add_argument("--plan", required=True, choices=("smoke", "full"))
            cmd.add_argument("--seed", type=int, default=26040000)
    args = parser.parse_args()
    if getattr(args, "workers", 1) < 1 or not 0 <= getattr(args, "seed", 0) < 2**64 - 20:
        parser.error("Use a positive worker count and a valid nonnegative seed below 2^64 - 20.")
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.command == "example":
        from .routing import gross

        counts, time = gross()
        print("Gross code, Fig. 10")
        print("CNOTs per round:", counts)
        print(f"Cycle duration: {time:.1f} us")
        return
    out = args.out.resolve()
    if out.is_relative_to(ROOT) and out.relative_to(ROOT).parts[:1] not in (("build",), ("runs",)):
        parser.error("Use build/ or runs/ within the checkout, or write outside it.")
    if out.exists():
        parser.error(f"Output already exists: {out}")
    out.mkdir(parents=True)
    if args.command == "plot":
        from .plots import render

        render(out)
    elif args.command == "verify":
        from .verify import verify

        verify(out, args.replay_decoder, args.workers)
    elif args.command == "sample":
        from .sampling import sample

        sample(out, args.plan, args.workers, args.seed)


if __name__ == "__main__":
    main()
