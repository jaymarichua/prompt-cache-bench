"""Deterministic multi-provider prefix-cache simulator."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

from prompt_cache_bench.models import Trace, flatten_turn, prefix_token_counts
from prompt_cache_bench.pricing import PRICE_CARDS, cost_usd
from prompt_cache_bench.providers_spec import min_tokens_for, spec_for

# Cached reads are modelled as cheaper prefill work. This is an estimate,
# not a measured time-to-first-token figure.
_CACHE_READ_TTFT_FACTOR = 0.15


@dataclass
class CacheEntry:
    prefix_hash: str
    tokens: int
    written_at: int
    last_access: int
    ttl_seconds: int
    ttl: str


@dataclass
class TurnResult:
    turn: int
    offset_seconds: int
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    uncached_tokens: int
    cache_hit: bool
    expired: bool
    ttl: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SimReport:
    trace: str
    provider: str
    model: str
    turns: list[TurnResult] = field(default_factory=list)
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    uncached_tokens: int = 0
    uncached_cost_usd: float = 0.0
    cached_cost_usd: float = 0.0
    cache_hit_ratio: float = 0.0
    estimated_ttft_speedup: float = 1.0
    price_card: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["turns"] = [turn.to_dict() for turn in self.turns]
        return payload


def simulate_trace(trace: Trace, provider: str) -> SimReport:
    spec = spec_for(provider)
    model = _model_for(trace, spec)
    minimum = min_tokens_for(provider, model)
    card = PRICE_CARDS[provider]
    store: dict[str, CacheEntry] = {}
    report = SimReport(
        trace=trace.name,
        provider=provider,
        model=model,
        price_card={
            "model": card.model,
            "input_per_mtok": card.input_per_mtok,
            "cache_write_5m_per_mtok": card.cache_write_5m_per_mtok,
            "cache_write_1h_per_mtok": card.cache_write_1h_per_mtok,
            "cache_read_per_mtok": card.cache_read_per_mtok,
            "notes": card.notes,
        },
    )
    default_ttl = trace.cache_ttl if trace.cache_ttl in spec.ttl_seconds else spec.default_ttl
    if provider == "openai" and default_ttl not in spec.ttl_seconds:
        default_ttl = spec.default_ttl
    if provider == "openai":
        default_ttl = spec.default_ttl

    for turn in trace.turns:
        result = _simulate_turn(
            turn_index=turn.index,
            turn_blocks=flatten_turn(turn),
            offset=turn.offset_seconds,
            store=store,
            spec=spec,
            minimum=minimum,
            default_ttl=turn.cache_ttl or default_ttl,
        )
        report.turns.append(result)
        report.input_tokens += result.input_tokens
        report.cache_read_tokens += result.cache_read_tokens
        report.cache_write_tokens += result.cache_write_tokens
        report.uncached_tokens += result.uncached_tokens

    report.uncached_cost_usd = cost_usd(
        card,
        uncached_tokens=report.input_tokens,
        cache_write_tokens=0,
        cache_read_tokens=0,
    )
    ttl_for_cost = "1h" if default_ttl == "1h" else "5m"
    report.cached_cost_usd = cost_usd(
        card,
        uncached_tokens=report.uncached_tokens,
        cache_write_tokens=report.cache_write_tokens,
        cache_read_tokens=report.cache_read_tokens,
        ttl=ttl_for_cost,
    )
    if report.input_tokens:
        report.cache_hit_ratio = report.cache_read_tokens / report.input_tokens
    report.estimated_ttft_speedup = _ttft_speedup(report)
    return report


def simulate_all(trace: Trace) -> dict[str, SimReport]:
    return {name: simulate_trace(trace, name) for name in ("anthropic", "openai", "bedrock")}


def _model_for(trace: Trace, spec) -> str:
    if trace.provider == spec.name and trace.model:
        return trace.model
    if trace.model and trace.model == spec.default_model:
        return trace.model
    return spec.default_model


def _simulate_turn(
    *,
    turn_index: int,
    turn_blocks,
    offset: int,
    store: dict[str, CacheEntry],
    spec,
    minimum: int,
    default_ttl: str,
) -> TurnResult:
    hashes = _prefix_hashes(turn_blocks)
    counts = prefix_token_counts(turn_blocks)
    input_tokens = counts[-1] if counts else 0
    breakpoints = _breakpoints(turn_blocks, spec, minimum, counts)
    ttl_used = default_ttl if default_ttl in spec.ttl_seconds else spec.default_ttl

    read_tokens = 0
    expired = False
    hit = False

    # Look up against entries written by earlier turns only. A write from the
    # current request is never counted as a read.
    if spec.automatic_prefix_cache:
        match, was_expired = _lookup_automatic(
            hashes=hashes,
            counts=counts,
            store=store,
            now=offset,
            spec=spec,
            minimum=minimum,
        )
        expired = was_expired
        if match:
            read_tokens = match
            hit = True
    elif breakpoints:
        for bp_index in reversed(breakpoints):
            match, was_expired = _lookup(
                hashes=hashes,
                counts=counts,
                start=bp_index,
                store=store,
                now=offset,
                spec=spec,
                minimum=minimum,
            )
            expired = expired or was_expired
            if match > read_tokens:
                read_tokens = match
                hit = True
                break

    if read_tokens:
        _refresh_prefix(store, hashes, counts, read_tokens, offset, spec)
    _expire(store, offset, spec)

    write_tokens = 0
    written_upto = read_tokens
    if spec.automatic_prefix_cache and input_tokens >= minimum:
        if input_tokens > read_tokens:
            write_tokens = input_tokens - read_tokens
        for index, prefix_tokens in enumerate(counts):
            if prefix_tokens < minimum:
                continue
            store[hashes[index]] = CacheEntry(
                prefix_hash=hashes[index],
                tokens=prefix_tokens,
                written_at=offset,
                last_access=offset,
                ttl_seconds=spec.ttl_seconds[spec.default_ttl],
                ttl=spec.default_ttl,
            )
        ttl_used = spec.default_ttl
    else:
        for bp_index in breakpoints:
            prefix_tokens = counts[bp_index]
            if prefix_tokens < minimum:
                continue
            ttl = turn_blocks[bp_index].cache_ttl or ttl_used
            if ttl not in spec.ttl_seconds:
                ttl = spec.default_ttl
            ttl_used = ttl
            entry_hash = hashes[bp_index]
            existing = store.get(entry_hash)
            if existing and not _is_expired(existing, offset, spec):
                existing.last_access = offset
                written_upto = max(written_upto, prefix_tokens)
                continue
            if prefix_tokens > written_upto:
                write_tokens += prefix_tokens - written_upto
                written_upto = prefix_tokens
            store[entry_hash] = CacheEntry(
                prefix_hash=entry_hash,
                tokens=prefix_tokens,
                written_at=offset,
                last_access=offset,
                ttl_seconds=spec.ttl_seconds[ttl],
                ttl=ttl,
            )

    accounted = read_tokens + write_tokens
    uncached_tokens = max(0, input_tokens - accounted)
    if read_tokens + write_tokens + uncached_tokens != input_tokens:
        uncached_tokens = max(0, input_tokens - read_tokens - write_tokens)
    return TurnResult(
        turn=turn_index,
        offset_seconds=offset,
        input_tokens=input_tokens,
        cache_read_tokens=read_tokens,
        cache_write_tokens=write_tokens,
        uncached_tokens=uncached_tokens,
        cache_hit=hit,
        expired=expired and not hit,
        ttl=ttl_used,
    )


def _breakpoints(blocks, spec, minimum: int, counts: list[int]) -> list[int]:
    indexes = [index for index, block in enumerate(blocks) if block.cache_breakpoint]
    if spec.breakpoint_required:
        return indexes[: spec.max_breakpoints] if len(indexes) > spec.max_breakpoints else indexes
    if indexes:
        return indexes[: spec.max_breakpoints]
    return []


def _lookup(
    *,
    hashes: list[str],
    counts: list[int],
    start: int,
    store: dict[str, CacheEntry],
    now: int,
    spec,
    minimum: int,
) -> tuple[int, bool]:
    expired = False
    window_start = max(0, start - spec.lookback_blocks + 1)
    for index in range(start, window_start - 1, -1):
        if counts[index] < minimum:
            continue
        entry = store.get(hashes[index])
        if entry is None:
            continue
        if _is_expired(entry, now, spec):
            expired = True
            continue
        return counts[index], expired
    return 0, expired


def _lookup_automatic(
    *,
    hashes: list[str],
    counts: list[int],
    store: dict[str, CacheEntry],
    now: int,
    spec,
    minimum: int,
) -> tuple[int, bool]:
    expired = False
    for index in range(len(hashes) - 1, -1, -1):
        if counts[index] < minimum:
            continue
        entry = store.get(hashes[index])
        if entry is None:
            continue
        if _is_expired(entry, now, spec):
            expired = True
            continue
        return counts[index], expired
    return 0, expired


def _refresh_prefix(
    store: dict[str, CacheEntry],
    hashes: list[str],
    counts: list[int],
    read_tokens: int,
    now: int,
    spec,
) -> None:
    for index, prefix_tokens in enumerate(counts):
        if prefix_tokens > read_tokens:
            break
        entry = store.get(hashes[index])
        if entry and not _is_expired(entry, now, spec):
            entry.last_access = now


def _expire(store: dict[str, CacheEntry], now: int, spec) -> None:
    stale = [key for key, entry in store.items() if _is_expired(entry, now, spec)]
    for key in stale:
        del store[key]


def _is_expired(entry: CacheEntry, now: int, spec) -> bool:
    anchor = entry.last_access if spec.sliding_ttl else entry.written_at
    return (now - anchor) > entry.ttl_seconds


def _prefix_hashes(blocks) -> list[str]:
    digest = hashlib.sha256()
    hashes: list[str] = []
    for block in blocks:
        digest.update(block.kind.encode("utf-8"))
        digest.update(b"\0")
        digest.update(block.canonical().encode("utf-8"))
        digest.update(b"\0")
        hashes.append(digest.hexdigest())
    return hashes


def _ttft_speedup(report: SimReport) -> float:
    if report.input_tokens <= 0:
        return 1.0
    baseline = float(report.input_tokens)
    cached = (
        report.uncached_tokens
        + report.cache_write_tokens
        + report.cache_read_tokens * _CACHE_READ_TTFT_FACTOR
    )
    if cached <= 0:
        return 1.0
    return baseline / cached
