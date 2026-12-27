"""Provider cache rules used by the offline simulator and linter."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    default_model: str
    min_cache_tokens: int
    max_breakpoints: int
    default_ttl: str
    ttl_seconds: dict[str, int]
    sliding_ttl: bool
    automatic_prefix_cache: bool
    lookback_blocks: int
    breakpoint_required: bool


ANTHROPIC = ProviderSpec(
    name="anthropic",
    default_model="claude-sonnet-4-6",
    min_cache_tokens=1024,
    max_breakpoints=4,
    default_ttl="5m",
    ttl_seconds={"5m": 300, "1h": 3600},
    sliding_ttl=True,
    automatic_prefix_cache=False,
    lookback_blocks=20,
    breakpoint_required=True,
)

OPENAI = ProviderSpec(
    name="openai",
    default_model="gpt-4.1",
    min_cache_tokens=1024,
    max_breakpoints=4,
    default_ttl="10m",
    ttl_seconds={"10m": 600, "5m": 300, "1h": 3600},
    sliding_ttl=True,
    automatic_prefix_cache=True,
    lookback_blocks=10_000,
    breakpoint_required=False,
)

BEDROCK = ProviderSpec(
    name="bedrock",
    default_model="anthropic.claude-sonnet-4-6",
    min_cache_tokens=1024,
    max_breakpoints=4,
    default_ttl="5m",
    ttl_seconds={"5m": 300, "1h": 3600},
    sliding_ttl=True,
    automatic_prefix_cache=False,
    lookback_blocks=20,
    breakpoint_required=True,
)

PROVIDERS = {
    "anthropic": ANTHROPIC,
    "openai": OPENAI,
    "bedrock": BEDROCK,
}

MODEL_MIN_TOKENS = {
    "claude-sonnet-4-6": 1024,
    "claude-sonnet-4-5": 1024,
    "claude-sonnet-5": 1024,
    "claude-opus-4-7": 2048,
    "claude-opus-4-6": 4096,
    "claude-opus-4-5": 4096,
    "claude-haiku-4-5": 4096,
    "gpt-4.1": 1024,
    "gpt-4o": 1024,
    "anthropic.claude-sonnet-4-6": 1024,
    "anthropic.claude-opus-4-7": 4096,
}


def spec_for(provider: str) -> ProviderSpec:
    try:
        return PROVIDERS[provider]
    except KeyError as exc:
        raise ValueError(f"unknown provider: {provider}") from exc


def min_tokens_for(provider: str, model: str | None) -> int:
    if model and model in MODEL_MIN_TOKENS:
        return MODEL_MIN_TOKENS[model]
    return spec_for(provider).min_cache_tokens
