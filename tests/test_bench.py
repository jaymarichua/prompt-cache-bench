from __future__ import annotations

from prompt_cache_bench.bench import run_bench
from prompt_cache_bench.paths import TRACE_NAMES, builtin_trace_paths


def test_builtin_suite_ships_six_traces():
    paths = builtin_trace_paths()
    assert [path.name for path in paths] == list(TRACE_NAMES)
    assert len(paths) == 6


def test_bench_runs_all_providers_and_improves_buggy_traces():
    report = run_bench()
    assert len(report.rows) == 18
    by_key = {(row.trace, row.provider): row for row in report.rows}
    for provider in ("anthropic", "openai", "bedrock"):
        buggy = by_key[("coding_agent_buggy_prefix", provider)]
        rag = by_key[("rag_analyst_volatile_order", provider)]
        clean = by_key[("coding_agent_clean", provider)]
        assert buggy.hit_after > buggy.hit_before
        assert rag.hit_after > rag.hit_before
        assert clean.hit_before > 0.5
        assert clean.lint_errors == 0
    assert report.mean_hit_after > 0.5
    assert report.gate_passed


def test_bench_min_hit_rate_gate():
    failed = run_bench(min_hit_rate=0.99)
    assert not failed.gate_passed
    passed = run_bench(min_hit_rate=0.4)
    assert passed.gate_passed
