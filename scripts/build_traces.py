#!/usr/bin/env python3
"""Generate the built-in agent traces."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIRS = [ROOT / "traces", ROOT / "src" / "prompt_cache_bench" / "data" / "traces"]


def pad(label: str, repeats: int) -> str:
    line = (
        f"{label} rule {{n:04d}}: keep the shared prefix byte-stable, place "
        "dynamic fields after reusable instructions, and record tool results "
        "without rewriting earlier blocks."
    )
    return "\n".join(line.format(n=i) for i in range(repeats))


def tools(order: list[str] | None = None) -> list[dict]:
    catalog = {
        "read_file": {
            "name": "read_file",
            "description": "Read a UTF-8 file from the workspace.",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
        "apply_patch": {
            "name": "apply_patch",
            "description": "Apply a unified diff to a workspace file.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "diff": {"type": "string"},
                },
                "required": ["path", "diff"],
            },
        },
        "run_tests": {
            "name": "run_tests",
            "description": "Run the project test command and return stdout.",
            "input_schema": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
            },
        },
        "search_docs": {
            "name": "search_docs",
            "description": "Search the static documentation corpus.",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
    names = order or ["apply_patch", "read_file", "run_tests", "search_docs"]
    return [catalog[name] for name in names]


def system_block(text: str, breakpoint: bool = False) -> dict:
    block = {"type": "text", "text": text, "stability": "static"}
    if breakpoint:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def user_text(text: str, stability: str, breakpoint: bool = False) -> dict:
    block = {"type": "text", "text": text, "stability": stability}
    if breakpoint:
        block["cache_control"] = {"type": "ephemeral"}
    return block


CODING_SYSTEM = (
    "You are a coding agent. Follow the repository conventions, write tests "
    "for behaviour changes, and keep the shared prompt prefix stable.\n"
    + pad("coding-agent", 90)
)

CLEAN_SYSTEM = (
    "You are a coding agent. Use the declared tools, keep system instructions "
    "unchanged for the session, and append new observations after the cached "
    "prefix.\n" + pad("clean-coding-agent", 90)
)

APPSEC_SYSTEM = (
    "You are an application-security reviewer. Read the pull request, apply "
    "the static review rubric, and report findings with file and line.\n"
    + pad("appsec-rubric", 90)
)

RAG_SYSTEM = (
    "You are a research analyst. Use only the supplied static handbook and "
    "the retrieved notes. Cite the handbook section for every claim.\n"
    + pad("rag-handbook", 90)
)

LOOP_SYSTEM = (
    "You are a long-horizon tool agent. Keep tools and system instructions "
    "fixed. Append each tool result. Do not rewrite earlier turns.\n"
    + pad("tool-loop", 90)
)

TTL_SYSTEM = (
    "You are a session agent. The static instructions below stay constant "
    "for the life of the cache entry.\n" + pad("ttl-session", 90)
)

HANDBOOK = pad("static-handbook", 70)


def write_all() -> None:
    traces = {
        "coding_agent_buggy_prefix.json": coding_agent_buggy_prefix(),
        "coding_agent_clean.json": coding_agent_clean(),
        "appsec_pr_reviewer.json": appsec_pr_reviewer(),
        "rag_analyst_volatile_order.json": rag_analyst_volatile_order(),
        "long_horizon_tool_loop.json": long_horizon_tool_loop(),
        "multi_turn_ttl_expiry.json": multi_turn_ttl_expiry(),
    }
    for directory in OUT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        for name, payload in traces.items():
            path = directory / name
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def coding_agent_buggy_prefix() -> dict:
    turns = []
    orders = [
        ["read_file", "apply_patch", "run_tests", "search_docs"],
        ["search_docs", "run_tests", "apply_patch", "read_file"],
        ["run_tests", "read_file", "search_docs", "apply_patch"],
        ["apply_patch", "search_docs", "read_file", "run_tests"],
    ]
    stamps = [
        "2026-03-01T09:00:00Z",
        "2026-03-01T09:01:10Z",
        "2026-03-01T09:02:40Z",
        "2026-03-01T09:04:05Z",
    ]
    queries = [
        "Find the failing unit test and identify the function under test.",
        "Read the function and propose a minimal patch.",
        "Apply the patch and run the tests.",
        "Summarise the remaining failure if any.",
    ]
    for index, (order, stamp, query) in enumerate(zip(orders, stamps, queries)):
        turns.append(
            {
                "index": index,
                "offset_seconds": index * 70,
                "system": [
                    system_block(
                        f"Current time: {stamp}\nrequest_id: req-{index}-aa11\n"
                        + CODING_SYSTEM,
                        breakpoint=True,
                    )
                ],
                "tools": tools(order),
                "messages": [
                    {
                        "role": "user",
                        "content": [user_text(query, "dynamic")],
                    }
                ],
            }
        )
    return {
        "name": "coding_agent_buggy_prefix",
        "description": (
            "Coding agent that injects a timestamp and request id into the "
            "system prompt and reorders tools on every turn."
        ),
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "cache_ttl": "5m",
        "turns": turns,
    }


def coding_agent_clean() -> dict:
    turns = []
    history: list[dict] = []
    queries = [
        "Find the failing unit test and identify the function under test.",
        "Read the function and propose a minimal patch.",
        "Apply the patch and run the tests.",
        "Summarise the remaining failure if any.",
    ]
    for index, query in enumerate(queries):
        history = history + [
            {"role": "user", "content": [user_text(query, "dynamic")]}
        ]
        turns.append(
            {
                "index": index,
                "offset_seconds": index * 40,
                "system": [system_block(CLEAN_SYSTEM, breakpoint=True)],
                "tools": tools(),
                "messages": list(history),
            }
        )
        history = history + [
            {
                "role": "assistant",
                "content": [
                    user_text(
                        f"Completed step {index + 1} and recorded the observation.",
                        "session",
                    )
                ],
            }
        ]
    return {
        "name": "coding_agent_clean",
        "description": "Coding agent with a stable system prefix, stable tools, and a breakpoint after the system prompt.",
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "cache_ttl": "5m",
        "turns": turns,
    }


def appsec_pr_reviewer() -> dict:
    rubric = (
        "Review rubric: check authn, authz, injection, secret handling, and "
        "unsafe deserialization. Use the static policy text below.\n" + pad("appsec-policy", 60)
    )
    turns = []
    diffs = [
        "Current diff: add session cookie without Secure flag.",
        "Current diff: interpolate user input into a SQL string.",
        "Current diff: log an API token at info level.",
    ]
    for index, diff in enumerate(diffs):
        turns.append(
            {
                "index": index,
                "offset_seconds": index * 50,
                "system": [system_block(APPSEC_SYSTEM, breakpoint=True)],
                "tools": tools(["read_file", "search_docs"]),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            user_text(rubric, "static", breakpoint=True),
                            user_text(diff, "dynamic"),
                            user_text(
                                f"Review pull request {index + 1} against the rubric.",
                                "dynamic",
                            ),
                        ],
                    }
                ],
            }
        )
    return {
        "name": "appsec_pr_reviewer",
        "description": "PR reviewer that keeps a static rubric ahead of the per-turn diff.",
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "cache_ttl": "5m",
        "turns": turns,
    }


def rag_analyst_volatile_order() -> dict:
    turns = []
    chunks = [
        "RAG chunk: retrieved note about cache TTLs from an unstable search.",
        "RAG chunk: retrieved note about a different handbook edition.",
        "RAG chunk: retrieved note that changes with every query rewrite.",
    ]
    for index, chunk in enumerate(chunks):
        turns.append(
            {
                "index": index,
                "offset_seconds": index * 35,
                "system": [system_block(RAG_SYSTEM, breakpoint=True)],
                "tools": tools(["search_docs", "read_file"]),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            user_text(chunk, "dynamic"),
                            user_text(
                                f"Question {index + 1}: what does the handbook say about prefix stability?",
                                "dynamic",
                            ),
                            user_text(HANDBOOK, "static", breakpoint=True),
                        ],
                    }
                ],
            }
        )
    return {
        "name": "rag_analyst_volatile_order",
        "description": "RAG analyst that places volatile retrieved chunks ahead of the static handbook.",
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "cache_ttl": "5m",
        "turns": turns,
    }


def long_horizon_tool_loop() -> dict:
    turns = []
    messages: list[dict] = [
        {
            "role": "user",
            "content": [
                user_text(
                    "Inspect the repository, run tests, and keep going until the suite is green.",
                    "dynamic",
                )
            ],
        }
    ]
    for index in range(8):
        turns.append(
            {
                "index": index,
                "offset_seconds": index * 25,
                "system": [system_block(LOOP_SYSTEM, breakpoint=True)],
                "tools": tools(),
                "messages": json.loads(json.dumps(messages)),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "name": "run_tests",
                        "input": {"target": f"tests/test_step_{index}.py"},
                        "stability": "session",
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_{index}",
                        "content": f"step {index} failed with assertion error in helper {index}",
                        "stability": "session",
                    }
                ],
            }
        )
    # Place a breakpoint on the last reusable history block of later turns by
    # marking the system prompt only. The growing history is still reusable
    # for OpenAI automatic caching; Anthropic lookback can miss after 20 blocks.
    return {
        "name": "long_horizon_tool_loop",
        "description": "Eight-turn tool loop with a stable system prefix and growing tool history.",
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "cache_ttl": "5m",
        "turns": turns,
    }


def multi_turn_ttl_expiry() -> dict:
    offsets = [0, 60, 120, 480, 520]
    turns = []
    history: list[dict] = []
    for index, offset in enumerate(offsets):
        history = history + [
            {
                "role": "user",
                "content": [
                    user_text(f"Continue the session at step {index + 1}.", "dynamic")
                ],
            }
        ]
        turns.append(
            {
                "index": index,
                "offset_seconds": offset,
                "system": [system_block(TTL_SYSTEM, breakpoint=True)],
                "tools": tools(["read_file", "search_docs"]),
                "messages": json.loads(json.dumps(history)),
            }
        )
        history = history + [
            {
                "role": "assistant",
                "content": [user_text(f"Acknowledged step {index + 1}.", "session")],
            }
        ]
    return {
        "name": "multi_turn_ttl_expiry",
        "description": (
            "Session whose fourth turn starts 480 seconds after the first "
            "request, past the 5-minute Anthropic and Bedrock TTL."
        ),
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "cache_ttl": "5m",
        "turns": turns,
    }


if __name__ == "__main__":
    write_all()
