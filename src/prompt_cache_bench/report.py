"""Terminal, JSON, and Markdown report helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from prompt_cache_bench.lint import LintReport
from prompt_cache_bench.optimize import OptimizeReport
from prompt_cache_bench.simulate import SimReport


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    line = "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    sep = "  ".join("-" * widths[index] for index in range(len(headers)))
    body = [
        "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)) for row in rows
    ]
    return "\n".join([line, sep, *body])


def lint_text(report: LintReport) -> str:
    if not report.findings:
        return f"{report.trace}: no prefix-stability findings"
    rows = [
        [item.rule, item.severity, str(item.turn), item.message] for item in report.findings
    ]
    table = format_table(["rule", "severity", "turn", "message"], rows)
    return f"{report.trace}: {report.error_count} error(s)\n{table}"


def sim_text(reports: Iterable[SimReport]) -> str:
    rows = []
    for report in reports:
        rows.append(
            [
                report.provider,
                report.model,
                f"{report.cache_hit_ratio:.3f}",
                str(report.cache_read_tokens),
                str(report.cache_write_tokens),
                str(report.uncached_tokens),
                f"{report.uncached_cost_usd:.6f}",
                f"{report.cached_cost_usd:.6f}",
                f"{report.estimated_ttft_speedup:.2f}x",
            ]
        )
    return format_table(
        [
            "provider",
            "model",
            "hit_ratio",
            "read",
            "write",
            "uncached",
            "usd_uncached",
            "usd_cached",
            "ttft",
        ],
        rows,
    )


def optimize_text(report: OptimizeReport) -> str:
    lines = [
        f"{report.trace} [{report.provider}]",
        f"hit rate  {report.before.cache_hit_ratio:.3f} -> {report.after.cache_hit_ratio:.3f}",
        (
            f"cached $  {report.before.cached_cost_usd:.6f} -> "
            f"{report.after.cached_cost_usd:.6f}"
        ),
        f"savings   {report.before.cached_cost_usd - report.after.cached_cost_usd:.6f}",
        "changes:",
    ]
    if report.changes:
        lines.extend(f"  - {item}" for item in report.changes)
    else:
        lines.append("  - none")
    return "\n".join(lines)


def markdown_sim(reports: Iterable[SimReport]) -> str:
    header = (
        "| provider | model | hit_ratio | read | write | uncached | "
        "usd_uncached | usd_cached | ttft |"
    )
    lines = [
        header,
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for report in reports:
        lines.append(
            "| "
            + " | ".join(
                [
                    report.provider,
                    report.model,
                    f"{report.cache_hit_ratio:.3f}",
                    str(report.cache_read_tokens),
                    str(report.cache_write_tokens),
                    str(report.uncached_tokens),
                    f"{report.uncached_cost_usd:.6f}",
                    f"{report.cached_cost_usd:.6f}",
                    f"{report.estimated_ttft_speedup:.2f}x",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def dumps(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)
