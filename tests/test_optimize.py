from __future__ import annotations

from prompt_cache_bench.lint import lint_trace
from prompt_cache_bench.models import flatten_turn, load_trace, tools_order_key
from prompt_cache_bench.optimize import optimize_trace
from prompt_cache_bench.simulate import simulate_trace


def test_optimize_repairs_buggy_coding_agent():
    trace = load_trace("traces/coding_agent_buggy_prefix.json")
    before = simulate_trace(trace, "anthropic")
    report = optimize_trace(trace, "anthropic")
    assert before.cache_hit_ratio == 0.0
    assert report.after.cache_hit_ratio > before.cache_hit_ratio
    assert report.after.cached_cost_usd < before.cached_cost_usd
    names = [tools_order_key(turn.tools) for turn in report.optimised.turns]
    assert len(set(names)) == 1
    lint = lint_trace(report.optimised, provider="anthropic")
    rules = {item.rule for item in lint.findings}
    assert "VOLATILE_SYSTEM_PREFIX" not in rules
    assert "UNSTABLE_TOOL_ORDER" not in rules
    assert "MID_CONVERSATION_SYSTEM_MUTATION" not in rules


def test_optimize_hoists_rag_handbook():
    trace = load_trace("traces/rag_analyst_volatile_order.json")
    report = optimize_trace(trace, "anthropic")
    assert report.after.cache_hit_ratio > report.before.cache_hit_ratio
    lint = lint_trace(report.optimised, provider="anthropic")
    assert "DYNAMIC_BEFORE_STATIC" not in {item.rule for item in lint.findings}


def test_optimize_respects_breakpoint_limit():
    trace = load_trace("traces/long_horizon_tool_loop.json")
    report = optimize_trace(trace, "anthropic")
    for turn in report.optimised.turns:
        count = sum(1 for block in flatten_turn(turn) if block.cache_breakpoint)
        assert count <= 4
    lint = lint_trace(report.optimised, provider="anthropic")
    assert "EXCESS_BREAKPOINTS" not in {item.rule for item in lint.findings}
    assert "BREAKPOINT_BELOW_THRESHOLD" not in {item.rule for item in lint.findings}
