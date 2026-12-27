"""Prefix layout and breakpoint optimiser."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

from prompt_cache_bench.lint import _volatile_hits
from prompt_cache_bench.models import (
    STABILITY_DYNAMIC,
    STABILITY_STATIC,
    Trace,
    flatten_turn,
    parse_trace,
    prefix_token_counts,
)
from prompt_cache_bench.providers_spec import min_tokens_for, spec_for
from prompt_cache_bench.simulate import SimReport, simulate_trace

_VOLATILE_LINE = re.compile(
    r"^.*(?:\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b|"
    r"(?:request[_-]?id|nonce|current time|generated at)\b).*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class OptimizeReport:
    trace: str
    provider: str
    before: SimReport
    after: SimReport
    optimised: Trace
    changes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace": self.trace,
            "provider": self.provider,
            "changes": self.changes,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "hit_rate_before": self.before.cache_hit_ratio,
            "hit_rate_after": self.after.cache_hit_ratio,
            "cost_before_usd": self.before.cached_cost_usd,
            "cost_after_usd": self.after.cached_cost_usd,
            "savings_usd": self.before.cached_cost_usd - self.after.cached_cost_usd,
        }


def optimize_trace(trace: Trace, provider: str) -> OptimizeReport:
    before = simulate_trace(trace, provider)
    optimised, changes = apply_optimizations(trace, provider)
    after = simulate_trace(optimised, provider)
    return OptimizeReport(
        trace=trace.name,
        provider=provider,
        before=before,
        after=after,
        optimised=optimised,
        changes=changes,
    )


def apply_optimizations(trace: Trace, provider: str) -> tuple[Trace, list[str]]:
    spec = spec_for(provider)
    minimum = min_tokens_for(provider, trace.model)
    payload = copy.deepcopy(trace.raw)
    changes: list[str] = []
    turns = payload.get("turns") or []
    canonical_system = None
    canonical_tools = None

    for index, turn in enumerate(turns):
        tools = list(turn.get("tools") or [])
        sorted_tools = sorted(tools, key=lambda item: str(item.get("name") or ""))
        if [item.get("name") for item in tools] != [item.get("name") for item in sorted_tools]:
            changes.append(f"turn {index}: canonicalised tool order")
        turn["tools"] = [_strip_tool_cache(item) for item in sorted_tools]
        if canonical_tools is None:
            canonical_tools = copy.deepcopy(turn["tools"])
        else:
            if turn["tools"] != canonical_tools:
                turn["tools"] = copy.deepcopy(canonical_tools)
                changes.append(f"turn {index}: restored stable tool definitions")

        system_text, extracted = _stabilise_system(turn.get("system"))
        if extracted:
            changes.append(f"turn {index}: moved volatile system fields out of the prefix")
            _append_volatile_note(turn, extracted)
        if canonical_system is None:
            canonical_system = system_text
        elif system_text != canonical_system:
            system_text = canonical_system
            changes.append(f"turn {index}: restored the first-turn system prompt")
        turn["system"] = _system_with_breakpoint_cleared(system_text)

        turn["messages"] = _hoist_static_messages(turn.get("messages") or [], index, changes)
        _clear_breakpoints(turn)

    rebuilt = parse_trace(payload)
    for turn in rebuilt.turns:
        _place_breakpoints(turn, spec.max_breakpoints, minimum, provider)
        _sync_turn_raw(turn)
        changes.append(f"turn {turn.index}: placed cache breakpoints")
    rebuilt.raw = payload
    rebuilt.raw["turns"] = [turn.raw for turn in rebuilt.turns]
    rebuilt.cache_ttl = trace.cache_ttl
    # Deduplicate change lines while preserving order.
    unique: list[str] = []
    for item in changes:
        if item not in unique:
            unique.append(item)
    return rebuilt, unique


def _stabilise_system(system: Any) -> tuple[str, list[str]]:
    if system is None:
        return "", []
    if isinstance(system, str):
        text = system
    elif isinstance(system, list):
        parts = []
        for item in system:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
        text = "\n".join(parts)
    else:
        text = str(system)
    extracted: list[str] = []
    kept: list[str] = []
    for line in text.splitlines():
        if _volatile_hits(line) or _VOLATILE_LINE.match(line):
            extracted.append(line)
        else:
            kept.append(line)
    return "\n".join(kept).strip(), extracted


def _system_with_breakpoint_cleared(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text, "stability": STABILITY_STATIC}]


def _append_volatile_note(turn: dict[str, Any], lines: list[str]) -> None:
    messages = list(turn.get("messages") or [])
    note = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Turn context:\n" + "\n".join(lines),
                "stability": STABILITY_DYNAMIC,
            }
        ],
    }
    messages.append(note)
    turn["messages"] = messages


def _hoist_static_messages(
    messages: list[dict[str, Any]], turn_index: int, changes: list[str]
) -> list[dict[str, Any]]:
    hoisted: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list) or len(content) < 2:
            hoisted.append(message)
            continue
        blocks = [_as_block(item) for item in content]
        static_blocks = [block for block in blocks if _block_stability(block) == STABILITY_STATIC]
        other_blocks = [block for block in blocks if _block_stability(block) != STABILITY_STATIC]
        if static_blocks and other_blocks and blocks != static_blocks + other_blocks:
            new_message = dict(message)
            new_message["content"] = static_blocks + other_blocks
            hoisted.append(new_message)
            changes.append(f"turn {turn_index}: hoisted static blocks ahead of dynamic content")
        else:
            hoisted.append(message)
    return hoisted


def _place_breakpoints(turn, max_breakpoints: int, minimum: int, provider: str) -> None:
    blocks = flatten_turn(turn)
    counts = prefix_token_counts(blocks)
    if not blocks:
        return
    candidates: list[int] = []
    # End of tools, end of system, end of last static message block, and last
    # reusable history block before the final dynamic suffix.
    last_tool = max((i for i, block in enumerate(blocks) if block.kind == "tool"), default=-1)
    last_system = max((i for i, block in enumerate(blocks) if block.kind == "system"), default=-1)
    last_static = max(
        (
            i
            for i, block in enumerate(blocks)
            if block.stability == STABILITY_STATIC and counts[i] >= minimum
        ),
        default=-1,
    )
    last_reusable = len(blocks) - 1
    # Keep the current-turn dynamic suffix outside the cached prefix.
    while last_reusable > 0 and blocks[last_reusable].stability == STABILITY_DYNAMIC:
        last_reusable -= 1
    for index in (last_tool, last_system, last_static, last_reusable):
        if (
            index >= 0
            and counts[index] >= minimum
            and blocks[index].stability != STABILITY_DYNAMIC
            and index not in candidates
        ):
            candidates.append(index)
    # Anthropic lookback is 20 blocks. Add stepping stones on long histories.
    if len(blocks) > 20:
        step = max(1, len(blocks) // max_breakpoints)
        for index in range(step, len(blocks), step):
            if (
                counts[index] >= minimum
                and blocks[index].stability != STABILITY_DYNAMIC
                and index not in candidates
            ):
                candidates.append(index)
    candidates = sorted(candidates)[-max_breakpoints:]
    if provider == "openai" and not candidates and counts[-1] >= minimum:
        # Automatic caching does not require markers, but an explicit marker
        # on the last reusable block documents the intended prefix.
        if last_reusable >= 0 and counts[last_reusable] >= minimum:
            candidates = [last_reusable]
    _apply_breakpoint_indexes(turn, blocks, candidates)


def _apply_breakpoint_indexes(turn, blocks, indexes: list[int]) -> None:
    wanted = set(indexes)
    cursor = 0
    tools = turn.raw.get("tools") or []
    for tool in tools:
        if cursor in wanted:
            tool["cache_control"] = {"type": "ephemeral"}
        cursor += 1
    system = turn.raw.get("system")
    if isinstance(system, list):
        for item in system:
            if isinstance(item, dict) and cursor in wanted:
                item["cache_control"] = {"type": "ephemeral", "ttl": turn.cache_ttl or "5m"}
            cursor += 1
    elif isinstance(system, str) and system:
        if cursor in wanted:
            turn.raw["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "stability": STABILITY_STATIC,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        cursor += 1
    for message in turn.raw.get("messages") or []:
        content = message.get("content")
        if isinstance(content, str):
            if cursor in wanted:
                message["content"] = [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            cursor += 1
            continue
        if isinstance(content, list):
            new_content = []
            for item in content:
                block = _as_block(item)
                if cursor in wanted:
                    block["cache_control"] = {"type": "ephemeral"}
                new_content.append(block)
                cursor += 1
            message["content"] = new_content
    turn.system = parse_trace({"turns": [turn.raw]}).turns[0].system
    turn.tools = turn.raw.get("tools") or []
    turn.messages = turn.raw.get("messages") or []


def _sync_turn_raw(turn) -> None:
    turn.raw["tools"] = turn.tools
    turn.raw["messages"] = turn.messages
    if isinstance(turn.raw.get("system"), str):
        turn.raw["system"] = [{"type": "text", "text": turn.raw["system"]}]


def _clear_breakpoints(turn: dict[str, Any]) -> None:
    turn.pop("cache_control", None)
    turn.pop("automatic_cache", None)
    for tool in turn.get("tools") or []:
        tool.pop("cache_control", None)
        tool.pop("cachePoint", None)
    system = turn.get("system")
    if isinstance(system, list):
        for item in system:
            if isinstance(item, dict):
                item.pop("cache_control", None)
                item.pop("cachePoint", None)
                item.pop("prompt_cache_breakpoint", None)
    for message in turn.get("messages") or []:
        content = message.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    item.pop("cache_control", None)
                    item.pop("cachePoint", None)
                    item.pop("prompt_cache_breakpoint", None)


def _strip_tool_cache(tool: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(tool)
    cleaned.pop("cache_control", None)
    cleaned.pop("cachePoint", None)
    return cleaned


def _as_block(item: Any) -> dict[str, Any]:
    if isinstance(item, str):
        return {"type": "text", "text": item}
    if isinstance(item, dict):
        return dict(item)
    return {"type": "text", "text": str(item)}


def _block_stability(block: dict[str, Any]) -> str:
    if block.get("stability"):
        return str(block["stability"])
    text = str(block.get("text") or "")
    if block.get("type") in {"tool_use", "tool_result"}:
        return "session"
    if len(text) >= 800:
        return STABILITY_STATIC
    return STABILITY_DYNAMIC
