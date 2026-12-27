from __future__ import annotations

from tests.helpers import make_trace, pad, tool

from prompt_cache_bench.lint import lint_trace
from prompt_cache_bench.models import load_trace
from prompt_cache_bench.paths import builtin_trace_paths


def _rules(report):
    return {item.rule for item in report.findings}


def test_clean_trace_has_no_findings():
    report = lint_trace(make_trace())
    assert report.findings == []


def test_volatile_system_prefix_detects_timestamp_uuid_and_request_id():
    system = (
        "Current time: 2026-03-01T09:00:00Z\n"
        "request_id: req-123\n"
        "nonce: abcdef\n"
        "session 123e4567-e89b-12d3-a456-426614174000\n"
        + pad("volatile")
    )
    report = lint_trace(make_trace(system=system))
    assert "VOLATILE_SYSTEM_PREFIX" in _rules(report)


def test_volatile_system_prefix_negative_control():
    report = lint_trace(make_trace(system=pad("stable-system")))
    assert "VOLATILE_SYSTEM_PREFIX" not in _rules(report)


def test_unstable_tool_order_detects_reorder():
    trace = make_trace()
    trace.turns[1].tools = [tool("beta"), tool("alpha")]
    trace.turns[1].raw["tools"] = trace.turns[1].tools
    report = lint_trace(trace)
    assert "UNSTABLE_TOOL_ORDER" in _rules(report)


def test_unstable_tool_order_negative_control():
    report = lint_trace(make_trace())
    assert "UNSTABLE_TOOL_ORDER" not in _rules(report)


def test_dynamic_before_static_detects_rag_ahead_of_handbook():
    handbook = pad("handbook", 70)
    turns = [
        {
            "index": 0,
            "offset_seconds": 0,
            "system": pad("rag-system"),
            "tools": [tool("search_docs")],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "RAG chunk: volatile retrieved note",
                            "stability": "dynamic",
                        },
                        {"type": "text", "text": handbook, "stability": "static"},
                    ],
                }
            ],
        }
    ]
    report = lint_trace(make_trace(turns=turns, system=pad("rag-system")))
    assert "DYNAMIC_BEFORE_STATIC" in _rules(report)


def test_dynamic_before_static_negative_control():
    handbook = pad("handbook", 70)
    turns = [
        {
            "index": 0,
            "offset_seconds": 0,
            "system": pad("rag-system"),
            "tools": [tool("search_docs")],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": handbook, "stability": "static"},
                        {
                            "type": "text",
                            "text": "RAG chunk: volatile retrieved note",
                            "stability": "dynamic",
                        },
                    ],
                }
            ],
        }
    ]
    report = lint_trace(make_trace(turns=turns, system=pad("rag-system")))
    assert "DYNAMIC_BEFORE_STATIC" not in _rules(report)


def test_mid_conversation_system_mutation():
    from prompt_cache_bench.models import parse_trace

    trace = make_trace()
    raw = dict(trace.raw)
    turns = [dict(trace.turns[0].raw), dict(trace.turns[1].raw)]
    turns[1]["system"] = pad("mutated-system")
    raw["turns"] = turns
    report = lint_trace(parse_trace(raw))
    assert "MID_CONVERSATION_SYSTEM_MUTATION" in _rules(report)


def test_system_mutation_negative_control():
    report = lint_trace(make_trace())
    assert "MID_CONVERSATION_SYSTEM_MUTATION" not in _rules(report)


def test_breakpoint_below_threshold():
    turns = [
        {
            "index": 0,
            "offset_seconds": 0,
            "system": [
                {
                    "type": "text",
                    "text": "short system prompt",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": [],
            "messages": [{"role": "user", "content": "hello"}],
        }
    ]
    report = lint_trace(make_trace(turns=turns), provider="anthropic")
    assert "BREAKPOINT_BELOW_THRESHOLD" in _rules(report)


def test_breakpoint_below_threshold_negative_control():
    report = lint_trace(make_trace(), provider="anthropic")
    assert "BREAKPOINT_BELOW_THRESHOLD" not in _rules(report)


def test_excess_breakpoints():
    system_blocks = []
    text = pad("excess")
    chunk = max(1, len(text) // 5)
    for i in range(5):
        system_blocks.append(
            {
                "type": "text",
                "text": text[i * chunk : (i + 1) * chunk] or f"block {i}",
                "cache_control": {"type": "ephemeral"},
            }
        )
    turns = [
        {
            "index": 0,
            "offset_seconds": 0,
            "system": system_blocks,
            "tools": [],
            "messages": [{"role": "user", "content": "hello"}],
        }
    ]
    report = lint_trace(make_trace(turns=turns), provider="anthropic")
    assert "EXCESS_BREAKPOINTS" in _rules(report)


def test_excess_breakpoints_negative_control():
    report = lint_trace(make_trace(), provider="anthropic")
    assert "EXCESS_BREAKPOINTS" not in _rules(report)


def test_builtin_buggy_and_clean_traces():
    by_name = {path.stem: load_trace(path) for path in builtin_trace_paths()}
    buggy = lint_trace(by_name["coding_agent_buggy_prefix"])
    clean = lint_trace(by_name["coding_agent_clean"])
    rag = lint_trace(by_name["rag_analyst_volatile_order"])
    assert "VOLATILE_SYSTEM_PREFIX" in _rules(buggy)
    assert "UNSTABLE_TOOL_ORDER" in _rules(buggy)
    assert clean.findings == []
    assert "DYNAMIC_BEFORE_STATIC" in _rules(rag)
