"""Command-line interface for prompt-cache-bench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from prompt_cache_bench import __version__
from prompt_cache_bench.bench import run_bench
from prompt_cache_bench.lint import lint_trace
from prompt_cache_bench.models import load_trace, write_trace
from prompt_cache_bench.optimize import optimize_trace
from prompt_cache_bench.providers import live_status, probe_live
from prompt_cache_bench.report import (
    dumps,
    format_table,
    lint_text,
    markdown_sim,
    optimize_text,
    sim_text,
)
from prompt_cache_bench.simulate import simulate_all, simulate_trace


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 2
    try:
        if args.command == "lint":
            return _cmd_lint(args)
        if args.command == "sim":
            return _cmd_sim(args)
        if args.command == "optimize":
            return _cmd_optimize(args)
        if args.command == "bench":
            return _cmd_bench(args)
        if args.command == "live":
            return _cmd_live(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.print_help()
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-cache-bench",
        description=(
            "Lint, simulate, optimise, and benchmark LLM prompt caching "
            "for Anthropic, OpenAI, and Amazon Bedrock agent workflows."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    lint = sub.add_parser("lint", help="run the prefix stability linter")
    lint.add_argument("trace", type=Path)
    lint.add_argument("--json", action="store_true", help="write a JSON report")
    lint.add_argument(
        "--fail-on-error",
        action="store_true",
        help="exit 1 when the linter reports any error",
    )
    lint.add_argument(
        "--provider",
        choices=("anthropic", "openai", "bedrock"),
        default=None,
        help="provider whose cache minimum is used for breakpoint checks",
    )

    sim = sub.add_parser("sim", help="simulate prefix caching for a trace")
    sim.add_argument("trace", type=Path)
    sim.add_argument(
        "--provider",
        choices=("anthropic", "openai", "bedrock", "all"),
        required=True,
    )
    sim.add_argument("--json", action="store_true")
    sim.add_argument("--markdown", action="store_true")

    optimize = sub.add_parser("optimize", help="rewrite prefix layout and breakpoints")
    optimize.add_argument("trace", type=Path)
    optimize.add_argument(
        "--provider",
        choices=("anthropic", "openai", "bedrock"),
        required=True,
    )
    optimize.add_argument("--out", type=Path, help="write the optimised trace")
    optimize.add_argument("--json", action="store_true")

    bench = sub.add_parser("bench", help="run the built-in agent workload suite")
    bench.add_argument("--json", action="store_true")
    bench.add_argument(
        "--min-hit-rate",
        type=float,
        default=None,
        help="fail when the mean post-optimisation hit rate is below this value",
    )
    bench.add_argument(
        "--live",
        action="store_true",
        help="also run optional live probes when API keys are present",
    )

    live = sub.add_parser("live", help="optional live provider probes")
    live.add_argument(
        "--provider",
        choices=("anthropic", "openai", "bedrock", "all"),
        default="all",
    )
    live.add_argument("--json", action="store_true")
    return parser


def _cmd_lint(args: argparse.Namespace) -> int:
    trace = load_trace(args.trace)
    report = lint_trace(trace, provider=args.provider)
    if args.json:
        print(dumps(report.to_dict()))
    else:
        print(lint_text(report))
    if args.fail_on_error and report.error_count:
        return 1
    return 0


def _cmd_sim(args: argparse.Namespace) -> int:
    trace = load_trace(args.trace)
    if args.provider == "all":
        reports = list(simulate_all(trace).values())
    else:
        reports = [simulate_trace(trace, args.provider)]
    if args.json:
        print(dumps([report.to_dict() for report in reports]))
    elif args.markdown:
        print(markdown_sim(reports))
    else:
        print(f"{trace.name}")
        print(sim_text(reports))
        print(
            "Costs use reference list prices in pricing.py. "
            "TTFT speedup is an estimate from token mix, not a measurement."
        )
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    trace = load_trace(args.trace)
    report = optimize_trace(trace, args.provider)
    if args.out:
        write_trace(report.optimised, args.out)
    if args.json:
        payload = report.to_dict()
        if args.out:
            payload["out"] = str(args.out)
        print(dumps(payload))
    else:
        print(optimize_text(report))
        if args.out:
            print(f"wrote {args.out}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_bench(min_hit_rate=args.min_hit_rate)
    if args.json:
        payload = report.to_dict()
        if args.live:
            payload["live"] = probe_live("all")
        print(dumps(payload))
    else:
        rows = [
            [
                row.trace,
                row.provider,
                str(row.lint_errors),
                f"{row.hit_before:.3f}",
                f"{row.hit_after:.3f}",
                f"{row.usd_before:.6f}",
                f"{row.usd_after:.6f}",
            ]
            for row in report.rows
        ]
        print(
            format_table(
                [
                    "trace",
                    "provider",
                    "lint",
                    "hit_before",
                    "hit_after",
                    "usd_before",
                    "usd_after",
                ],
                rows,
            )
        )
        print(f"mean_hit_after {report.mean_hit_after:.3f}")
        if report.min_hit_rate is not None:
            state = "pass" if report.gate_passed else "fail"
            print(f"min_hit_rate {report.min_hit_rate:.3f} {state}")
        print(
            "Offline bench uses the deterministic simulator. "
            "Live provider numbers are not fabricated."
        )
        if args.live:
            live = probe_live("all")
            print(dumps(live))
    if not report.gate_passed:
        return 1
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    result = probe_live(args.provider)
    if args.json:
        print(dumps(result))
    else:
        status = live_status()
        print(status["offline_note"])
        print(
            f"ANTHROPIC_API_KEY={'set' if status['anthropic_key_present'] else 'unset'}  "
            f"OPENAI_API_KEY={'set' if status['openai_key_present'] else 'unset'}"
        )
        for name, probe in result["probes"].items():
            if probe.get("skipped"):
                print(f"{name}: skipped ({probe.get('reason')})")
            else:
                print(f"{name}: collected live usage")
                print(dumps(probe))
    return 0
