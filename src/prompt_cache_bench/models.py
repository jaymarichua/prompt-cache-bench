"""Trace loading and prompt-block normalisation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prompt_cache_bench.tokens import estimate_tokens

STABILITY_STATIC = "static"
STABILITY_SESSION = "session"
STABILITY_DYNAMIC = "dynamic"


@dataclass
class Block:
    kind: str
    text: str
    role: str | None = None
    stability: str | None = None
    cache_breakpoint: bool = False
    cache_ttl: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)

    def canonical(self) -> str:
        return self.text


@dataclass
class Turn:
    index: int
    offset_seconds: int
    system: list[Block]
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    automatic_cache: bool = False
    cache_ttl: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    name: str
    description: str
    provider: str | None
    model: str | None
    cache_ttl: str
    turns: list[Turn]
    raw: dict[str, Any]
    path: Path | None = None


def load_trace(path: str | Path) -> Trace:
    trace_path = Path(path)
    with trace_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    trace = parse_trace(data)
    trace.path = trace_path
    if not trace.name:
        trace.name = trace_path.stem
    return trace


def parse_trace(data: dict[str, Any]) -> Trace:
    turns_raw = data.get("turns")
    if not isinstance(turns_raw, list) or not turns_raw:
        raise ValueError("trace must contain a non-empty 'turns' array")
    turns = [_parse_turn(item, index) for index, item in enumerate(turns_raw)]
    return Trace(
        name=str(data.get("name") or data.get("id") or ""),
        description=str(data.get("description") or ""),
        provider=data.get("provider"),
        model=data.get("model"),
        cache_ttl=str(data.get("cache_ttl") or "5m"),
        turns=turns,
        raw=data,
    )


def dump_trace(trace: Trace) -> dict[str, Any]:
    payload = dict(trace.raw)
    payload["name"] = trace.name
    payload["description"] = trace.description
    if trace.provider:
        payload["provider"] = trace.provider
    if trace.model:
        payload["model"] = trace.model
    payload["cache_ttl"] = trace.cache_ttl
    payload["turns"] = [turn.raw for turn in trace.turns]
    return payload


def write_trace(trace: Trace, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(dump_trace(trace), handle, indent=2, ensure_ascii=True)
        handle.write("\n")


def flatten_turn(turn: Turn) -> list[Block]:
    blocks: list[Block] = []
    for tool in turn.tools:
        blocks.append(
            Block(
                kind="tool",
                text=_canonical_tool(tool),
                stability=STABILITY_STATIC,
                cache_breakpoint=bool(tool.get("cache_control") or tool.get("cachePoint")),
                cache_ttl=_ttl_of(tool),
                raw=tool,
            )
        )
    blocks.extend(turn.system)
    for message in turn.messages:
        role = str(message.get("role") or "user")
        for block in _content_blocks(message.get("content"), role=role):
            blocks.append(block)
    if turn.automatic_cache and blocks and not blocks[-1].cache_breakpoint:
        blocks[-1].cache_breakpoint = True
        blocks[-1].cache_ttl = blocks[-1].cache_ttl or turn.cache_ttl
    return blocks


def prefix_token_counts(blocks: list[Block]) -> list[int]:
    total = 0
    counts: list[int] = []
    for block in blocks:
        total += block.tokens
        counts.append(total)
    return counts


def system_text(turn: Turn) -> str:
    return "\n".join(block.text for block in turn.system)


def tools_fingerprint(tools: list[dict[str, Any]]) -> str:
    return json.dumps([_tool_identity(tool) for tool in tools], sort_keys=True)


def tools_order_key(tools: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(str(tool.get("name") or "") for tool in tools)


def _parse_turn(item: dict[str, Any], index: int) -> Turn:
    if not isinstance(item, dict):
        raise ValueError(f"turn {index} must be an object")
    system = _system_blocks(item.get("system"))
    tools = item.get("tools") or []
    if not isinstance(tools, list):
        raise ValueError(f"turn {index} tools must be an array")
    messages = item.get("messages") or []
    if not isinstance(messages, list):
        raise ValueError(f"turn {index} messages must be an array")
    automatic = bool(item.get("cache_control") or item.get("automatic_cache"))
    ttl = _ttl_of(item) or _ttl_of(item.get("cache_control") or {})
    offset = item.get("offset_seconds")
    if offset is None and item.get("timestamp"):
        offset = 0
    return Turn(
        index=int(item.get("index", index)),
        offset_seconds=int(offset or 0),
        system=system,
        tools=tools,
        messages=messages,
        automatic_cache=automatic,
        cache_ttl=ttl,
        raw=item,
    )


def _system_blocks(system: Any) -> list[Block]:
    if system is None:
        return []
    if isinstance(system, str):
        return [Block(kind="system", text=system, role="system", stability=STABILITY_STATIC)]
    if isinstance(system, list):
        blocks: list[Block] = []
        for item in system:
            if isinstance(item, str):
                blocks.append(
                    Block(
                        kind="system",
                        text=item,
                        role="system",
                        stability=STABILITY_STATIC,
                    )
                )
            elif isinstance(item, dict):
                blocks.append(_block_from_dict(item, kind="system", role="system"))
            else:
                raise ValueError("system entries must be strings or objects")
        return blocks
    raise ValueError("system must be a string or an array")


def _content_blocks(content: Any, *, role: str) -> list[Block]:
    if content is None:
        return []
    if isinstance(content, str):
        return [
            Block(
                kind="message",
                text=content,
                role=role,
                stability=_infer_stability(role, content, None),
            )
        ]
    if isinstance(content, list):
        blocks: list[Block] = []
        for item in content:
            if isinstance(item, str):
                blocks.append(
                    Block(
                        kind="message",
                        text=item,
                        role=role,
                        stability=_infer_stability(role, item, None),
                    )
                )
            elif isinstance(item, dict):
                blocks.append(_block_from_dict(item, kind="message", role=role))
            else:
                raise ValueError("message content entries must be strings or objects")
        return blocks
    raise ValueError("message content must be a string or an array")


def _block_from_dict(item: dict[str, Any], *, kind: str, role: str) -> Block:
    text = _block_text(item)
    stability = item.get("stability") or _infer_stability(role, text, item)
    return Block(
        kind=kind,
        text=text,
        role=role,
        stability=str(stability) if stability else None,
        cache_breakpoint=bool(
            item.get("cache_control")
            or item.get("cachePoint")
            or item.get("prompt_cache_breakpoint")
        ),
        cache_ttl=_ttl_of(item),
        raw=item,
    )


def _block_text(item: dict[str, Any]) -> str:
    if "text" in item:
        return str(item.get("text") or "")
    if item.get("type") == "tool_use":
        return json.dumps(
            {
                "type": "tool_use",
                "name": item.get("name"),
                "input": item.get("input"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    if item.get("type") == "tool_result":
        content = item.get("content")
        if isinstance(content, str):
            body = content
        else:
            body = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return f"tool_result:{item.get('tool_use_id', '')}:{body}"
    return json.dumps(item, sort_keys=True, separators=(",", ":"))


def _infer_stability(role: str, text: str, item: dict[str, Any] | None) -> str | None:
    if item:
        label = str(item.get("type") or "")
        if label in {"tool_use", "tool_result"}:
            return STABILITY_SESSION
        if item.get("stability"):
            return str(item["stability"])
    if role == "system":
        return STABILITY_STATIC
    lowered = text.lower()
    if "retrieved" in lowered or "rag chunk" in lowered or "current diff" in lowered:
        return STABILITY_DYNAMIC
    if role == "user" and estimate_tokens(text) < 80:
        return STABILITY_DYNAMIC
    if estimate_tokens(text) >= 256:
        return STABILITY_STATIC
    return STABILITY_SESSION


def _canonical_tool(tool: dict[str, Any]) -> str:
    return json.dumps(_tool_identity(tool), sort_keys=True, separators=(",", ":"))


def _tool_identity(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": tool.get("name"),
        "description": tool.get("description"),
        "input_schema": tool.get("input_schema") or tool.get("parameters") or {},
    }


def _ttl_of(item: Any) -> str | None:
    if not isinstance(item, dict):
        return None
    for key in ("cache_control", "cachePoint", "prompt_cache_breakpoint"):
        nested = item.get(key)
        if isinstance(nested, dict) and nested.get("ttl"):
            return str(nested["ttl"])
    if item.get("ttl"):
        return str(item["ttl"])
    cache_control = item.get("cache_control")
    if isinstance(cache_control, dict) and cache_control.get("ttl"):
        return str(cache_control["ttl"])
    return None
