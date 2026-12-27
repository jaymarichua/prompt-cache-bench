from __future__ import annotations

from prompt_cache_bench.models import parse_trace
from prompt_cache_bench.tokens import estimate_tokens


def pad(label: str, repeats: int = 90) -> str:
    line = (
        f"{label} instruction {{n:04d}} remains stable across turns and is safe "
        "to place at the front of the prompt prefix."
    )
    text = "\n".join(line.format(n=i) for i in range(repeats))
    assert estimate_tokens(text) >= 1024
    return text


def tool(name: str) -> dict:
    return {
        "name": name,
        "description": f"{name} helper",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }


def make_trace(**overrides):
    system = overrides.pop("system", pad("base"))
    tools = overrides.pop("tools", [tool("alpha"), tool("beta")])
    turns = overrides.pop("turns", None)
    if turns is None:
        turns = [
            {
                "index": 0,
                "offset_seconds": 0,
                "system": [
                    {
                        "type": "text",
                        "text": system,
                        "stability": "static",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "tools": tools,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "First question.", "stability": "dynamic"}
                        ],
                    }
                ],
            },
            {
                "index": 1,
                "offset_seconds": 30,
                "system": [
                    {
                        "type": "text",
                        "text": system,
                        "stability": "static",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "tools": tools,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "First question.", "stability": "dynamic"}
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "First answer.", "stability": "session"}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Second question.", "stability": "dynamic"}
                        ],
                    },
                ],
            },
        ]
    payload = {
        "name": overrides.pop("name", "fixture"),
        "description": "test fixture",
        "provider": overrides.pop("provider", "anthropic"),
        "model": overrides.pop("model", "claude-sonnet-4-6"),
        "cache_ttl": overrides.pop("cache_ttl", "5m"),
        "turns": turns,
    }
    payload.update(overrides)
    return parse_trace(payload)
