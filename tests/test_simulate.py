from __future__ import annotations

from tests.helpers import make_trace, tool

from prompt_cache_bench.models import load_trace, parse_trace
from prompt_cache_bench.simulate import simulate_trace


def _assert_accounting(report):
    for turn in report.turns:
        assert (
            turn.cache_read_tokens + turn.cache_write_tokens + turn.uncached_tokens
            == turn.input_tokens
        )
    assert report.turns[0].cache_read_tokens == 0


def test_anthropic_prefix_hit_and_accounting():
    report = simulate_trace(make_trace(), "anthropic")
    _assert_accounting(report)
    assert report.turns[1].cache_hit
    assert report.turns[1].cache_read_tokens > 0
    assert report.cache_hit_ratio > 0.4
    assert report.cached_cost_usd < report.uncached_cost_usd


def test_openai_and_bedrock_prefix_hit():
    for provider in ("openai", "bedrock"):
        report = simulate_trace(make_trace(), provider)
        _assert_accounting(report)
        assert report.turns[1].cache_hit
        assert report.cache_hit_ratio > 0.4


def test_prefix_invalidation_on_tool_reorder():
    trace = make_trace()
    trace.turns[1].tools = [tool("beta"), tool("alpha")]
    trace.turns[1].raw["tools"] = trace.turns[1].tools
    for provider in ("anthropic", "openai", "bedrock"):
        report = simulate_trace(trace, provider)
        _assert_accounting(report)
        assert not report.turns[1].cache_hit
        assert report.turns[1].cache_read_tokens == 0


def test_anthropic_ttl_expiry_and_one_hour_ttl():
    trace = make_trace(cache_ttl="5m")
    trace.turns[1].offset_seconds = 400
    trace.turns[1].raw["offset_seconds"] = 400
    expired = simulate_trace(trace, "anthropic")
    assert expired.turns[1].expired
    assert not expired.turns[1].cache_hit

    long_ttl = make_trace(cache_ttl="1h")
    long_ttl.turns[0].raw["system"][0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    long_ttl.turns[1].raw["system"][0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    rebuilt = parse_trace(long_ttl.raw)
    rebuilt.turns[1].offset_seconds = 400
    rebuilt.turns[1].raw["offset_seconds"] = 400
    kept = simulate_trace(rebuilt, "anthropic")
    assert kept.turns[1].cache_hit
    assert not kept.turns[1].expired


def test_openai_sliding_window_survives_six_minutes_and_expires_after_idle():
    trace = make_trace()
    trace.turns[1].offset_seconds = 360
    trace.turns[1].raw["offset_seconds"] = 360
    alive = simulate_trace(trace, "openai")
    assert alive.turns[1].cache_hit

    idle = make_trace()
    idle.turns[1].offset_seconds = 700
    idle.turns[1].raw["offset_seconds"] = 700
    dead = simulate_trace(idle, "openai")
    assert dead.turns[1].expired
    assert not dead.turns[1].cache_hit


def test_bedrock_five_minute_ttl():
    trace = make_trace()
    trace.turns[1].offset_seconds = 400
    trace.turns[1].raw["offset_seconds"] = 400
    report = simulate_trace(trace, "bedrock")
    assert report.turns[1].expired
    assert not report.turns[1].cache_hit


def test_builtin_ttl_trace_expires_on_anthropic_and_bedrock():
    trace = load_trace("traces/multi_turn_ttl_expiry.json")
    anthropic = simulate_trace(trace, "anthropic")
    bedrock = simulate_trace(trace, "bedrock")
    openai = simulate_trace(trace, "openai")
    assert anthropic.turns[3].expired
    assert bedrock.turns[3].expired
    assert openai.turns[3].cache_hit
    _assert_accounting(anthropic)


def test_breakpoint_below_threshold_does_not_write_cache():
    turns = [
        {
            "index": 0,
            "offset_seconds": 0,
            "system": [
                {
                    "type": "text",
                    "text": "tiny",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": [],
            "messages": [{"role": "user", "content": "hello"}],
        },
        {
            "index": 1,
            "offset_seconds": 10,
            "system": [
                {
                    "type": "text",
                    "text": "tiny",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": [],
            "messages": [{"role": "user", "content": "hello again"}],
        },
    ]
    report = simulate_trace(make_trace(turns=turns), "anthropic")
    assert report.cache_write_tokens == 0
    assert report.cache_read_tokens == 0
