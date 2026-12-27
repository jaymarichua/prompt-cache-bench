"""Built-in agent workload suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from prompt_cache_bench.lint import lint_trace
from prompt_cache_bench.models import load_trace
from prompt_cache_bench.optimize import optimize_trace
from prompt_cache_bench.paths import builtin_trace_paths
from prompt_cache_bench.simulate import simulate_trace

PROVIDERS = ("anthropic", "openai", "bedrock")


@dataclass
class BenchRow:
    trace: str
    provider: str
    lint_errors: int
    hit_before: float
    hit_after: float
    usd_before: float
    usd_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace": self.trace,
            "provider": self.provider,
            "lint_errors": self.lint_errors,
            "hit_before": self.hit_before,
            "hit_after": self.hit_after,
            "usd_before": self.usd_before,
            "usd_after": self.usd_after,
            "savings_usd": self.usd_before - self.usd_after,
        }


@dataclass
class BenchReport:
    rows: list[BenchRow]
    mean_hit_after: float
    min_hit_rate: float | None
    gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_hit_after": self.mean_hit_after,
            "min_hit_rate": self.min_hit_rate,
            "gate_passed": self.gate_passed,
            "rows": [row.to_dict() for row in self.rows],
        }


def run_bench(min_hit_rate: float | None = None) -> BenchReport:
    rows: list[BenchRow] = []
    for path in builtin_trace_paths():
        trace = load_trace(path)
        lint = lint_trace(trace)
        for provider in PROVIDERS:
            before = simulate_trace(trace, provider)
            optimised = optimize_trace(trace, provider)
            rows.append(
                BenchRow(
                    trace=trace.name or path.stem,
                    provider=provider,
                    lint_errors=lint.error_count,
                    hit_before=before.cache_hit_ratio,
                    hit_after=optimised.after.cache_hit_ratio,
                    usd_before=before.cached_cost_usd,
                    usd_after=optimised.after.cached_cost_usd,
                )
            )
    mean_hit = sum(row.hit_after for row in rows) / len(rows) if rows else 0.0
    gate_passed = True if min_hit_rate is None else mean_hit >= min_hit_rate
    return BenchReport(
        rows=rows,
        mean_hit_after=mean_hit,
        min_hit_rate=min_hit_rate,
        gate_passed=gate_passed,
    )
