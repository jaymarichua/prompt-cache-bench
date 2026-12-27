"""Prefix stability linter for multi-turn agent traces."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from prompt_cache_bench.models import (
    STABILITY_DYNAMIC,
    STABILITY_STATIC,
    Trace,
    flatten_turn,
    prefix_token_counts,
    system_text,
    tools_fingerprint,
    tools_order_key,
)
from prompt_cache_bench.providers_spec import min_tokens_for, spec_for

RULES = (
    "VOLATILE_SYSTEM_PREFIX",
    "UNSTABLE_TOOL_ORDER",
    "DYNAMIC_BEFORE_STATIC",
    "MID_CONVERSATION_SYSTEM_MUTATION",
    "BREAKPOINT_BELOW_THRESHOLD",
    "EXCESS_BREAKPOINTS",
)

_UUID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_ISO_DATETIME = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\b"
)
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_REQUEST_ID = re.compile(
    r"\b(?:request[_-]?id|req[_-]?id|correlation[_-]?id|trace[_-]?id)\b\s*[:=]\s*\S+",
    re.IGNORECASE,
)
_NONCE = re.compile(r"\b(?:nonce|csrf[_-]?token|random[_-]?id)\b\s*[:=]\s*\S+", re.IGNORECASE)
_UNIX_TS = re.compile(r"\b(?:timestamp|unix[_-]?time|epoch)\b\s*[:=]\s*\d{10,13}\b", re.IGNORECASE)
_CLOCK = re.compile(r"\b(?:current time|generated at|now is)\b", re.IGNORECASE)


@dataclass
class Finding:
    rule: str
    severity: str
    turn: int
    message: str
    detail: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LintReport:
    trace: str
    findings: list[Finding]

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.findings if item.severity == "error")

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace": self.trace,
            "error_count": self.error_count,
            "finding_count": len(self.findings),
            "findings": [item.to_dict() for item in self.findings],
        }


def lint_trace(trace: Trace, provider: str | None = None) -> LintReport:
    provider_name = provider or trace.provider or "anthropic"
    findings: list[Finding] = []
    findings.extend(_volatile_system_prefix(trace))
    findings.extend(_unstable_tool_order(trace))
    findings.extend(_dynamic_before_static(trace))
    findings.extend(_system_mutation(trace))
    findings.extend(_breakpoint_below_threshold(trace, provider_name))
    findings.extend(_excess_breakpoints(trace, provider_name))
    return LintReport(trace=trace.name, findings=findings)


def _volatile_system_prefix(trace: Trace) -> list[Finding]:
    findings: list[Finding] = []
    for turn in trace.turns:
        early = _early_prefix_text(turn)
        hits = _volatile_hits(early)
        if hits:
            findings.append(
                Finding(
                    rule="VOLATILE_SYSTEM_PREFIX",
                    severity="error",
                    turn=turn.index,
                    message=(
                        "system prompt or early static prefix contains volatile "
                        f"values: {', '.join(hits)}"
                    ),
                    detail={"matches": hits},
                )
            )
    return findings


def _unstable_tool_order(trace: Trace) -> list[Finding]:
    findings: list[Finding] = []
    if not trace.turns:
        return findings
    baseline_order = tools_order_key(trace.turns[0].tools)
    baseline_fp = tools_fingerprint(trace.turns[0].tools)
    baseline_set = set(baseline_order)
    for turn in trace.turns[1:]:
        order = tools_order_key(turn.tools)
        fingerprint = tools_fingerprint(turn.tools)
        if fingerprint == baseline_fp:
            continue
        same_set = set(order) == baseline_set and len(order) == len(baseline_order)
        if same_set and order != baseline_order:
            message = "tool definitions are reordered relative to the first turn"
        else:
            message = "tool definitions are mutated relative to the first turn"
        findings.append(
            Finding(
                rule="UNSTABLE_TOOL_ORDER",
                severity="error",
                turn=turn.index,
                message=message,
                detail={"first_turn": list(baseline_order), "this_turn": list(order)},
            )
        )
    return findings


def _dynamic_before_static(trace: Trace) -> list[Finding]:
    findings: list[Finding] = []
    for turn in trace.turns:
        blocks = flatten_turn(turn)
        seen_dynamic = False
        dynamic_preview = ""
        for block in blocks:
            if block.kind == "tool":
                continue
            if block.stability == STABILITY_DYNAMIC:
                seen_dynamic = True
                dynamic_preview = block.text[:80]
                continue
            if seen_dynamic and block.stability == STABILITY_STATIC and block.tokens >= 128:
                findings.append(
                    Finding(
                        rule="DYNAMIC_BEFORE_STATIC",
                        severity="error",
                        turn=turn.index,
                        message=(
                            "dynamic content appears before a large static block, "
                            "so the static prefix cannot be reused"
                        ),
                        detail={
                            "dynamic_preview": dynamic_preview,
                            "static_tokens": block.tokens,
                        },
                    )
                )
                break
    return findings


def _system_mutation(trace: Trace) -> list[Finding]:
    findings: list[Finding] = []
    if not trace.turns:
        return findings
    baseline = system_text(trace.turns[0])
    for turn in trace.turns[1:]:
        current = system_text(turn)
        if current != baseline:
            findings.append(
                Finding(
                    rule="MID_CONVERSATION_SYSTEM_MUTATION",
                    severity="error",
                    turn=turn.index,
                    message="system prompt changed after the first turn",
                    detail={
                        "first_turn_chars": len(baseline),
                        "this_turn_chars": len(current),
                    },
                )
            )
    return findings


def _breakpoint_below_threshold(trace: Trace, provider: str) -> list[Finding]:
    findings: list[Finding] = []
    minimum = min_tokens_for(provider, trace.model)
    for turn in trace.turns:
        blocks = flatten_turn(turn)
        counts = prefix_token_counts(blocks)
        for index, block in enumerate(blocks):
            if not block.cache_breakpoint:
                continue
            prefix_tokens = counts[index]
            if prefix_tokens < minimum:
                findings.append(
                    Finding(
                        rule="BREAKPOINT_BELOW_THRESHOLD",
                        severity="error",
                        turn=turn.index,
                        message=(
                            f"cache breakpoint at block {index} covers {prefix_tokens} "
                            f"tokens, below the {minimum}-token minimum for {provider}"
                        ),
                        detail={
                            "block_index": index,
                            "prefix_tokens": prefix_tokens,
                            "minimum": minimum,
                            "provider": provider,
                        },
                    )
                )
    return findings


def _excess_breakpoints(trace: Trace, provider: str) -> list[Finding]:
    findings: list[Finding] = []
    spec = spec_for(provider if provider in {"anthropic", "openai", "bedrock"} else "anthropic")
    # The published Anthropic and Bedrock limit is 4 explicit breakpoints.
    # OpenAI GPT-5.6+ also caps cache writes at 4. Lint uses 4 for every provider.
    limit = spec.max_breakpoints
    for turn in trace.turns:
        blocks = flatten_turn(turn)
        count = sum(1 for block in blocks if block.cache_breakpoint)
        if turn.automatic_cache:
            # flatten_turn already marks the last block when automatic cache is set
            # and the last block had no explicit marker. Count unique markers only.
            pass
        if count > limit:
            findings.append(
                Finding(
                    rule="EXCESS_BREAKPOINTS",
                    severity="error",
                    turn=turn.index,
                    message=(
                        f"{count} explicit cache breakpoints exceed the {limit} "
                        f"breakpoint limit for {spec.name}"
                    ),
                    detail={"count": count, "limit": limit, "provider": spec.name},
                )
            )
    return findings


def _early_prefix_text(turn) -> str:
    parts = [system_text(turn)]
    for tool in turn.tools:
        parts.append(str(tool.get("name") or ""))
        parts.append(str(tool.get("description") or ""))
    blocks = flatten_turn(turn)
    budget = 0
    for block in blocks:
        if block.kind == "message" and block.stability == STABILITY_STATIC:
            parts.append(block.text)
        budget += block.tokens
        if budget >= 512 and block.kind == "message":
            break
    return "\n".join(parts)


def _volatile_hits(text: str) -> list[str]:
    hits: list[str] = []
    checks = (
        ("uuid", _UUID),
        ("iso_datetime", _ISO_DATETIME),
        ("iso_date", _ISO_DATE),
        ("request_id", _REQUEST_ID),
        ("nonce", _NONCE),
        ("unix_timestamp", _UNIX_TS),
        ("clock_phrase", _CLOCK),
    )
    for label, pattern in checks:
        if pattern.search(text):
            hits.append(label)
    return hits
