"""Public list-price constants used as offline reference rates.

These figures are USD per million tokens. They are reference rates for
comparing uncached and cached input cost. They are not invoices, quotes, or
a guarantee of current provider pricing. Check the provider price page before
using the numbers for budgeting.

Sources consulted for the constants below:
- Anthropic Claude Sonnet 4.6 list prices: input 3.00, 5-minute cache write
  3.75, 1-hour cache write 6.00, cache read 0.30.
- OpenAI GPT-4.1 list prices: input 2.00, cached input 0.50. This model
  generation does not publish a separate cache-write premium.
- Amazon Bedrock Claude Sonnet 4.6 global list prices used here match the
  Anthropic Sonnet 4.6 cache multipliers: write 1.25x input for 5 minutes,
  read 0.10x input.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PriceCard:
    provider: str
    model: str
    input_per_mtok: float
    cache_write_5m_per_mtok: float
    cache_write_1h_per_mtok: float
    cache_read_per_mtok: float
    notes: str


ANTHROPIC_SONNET_46 = PriceCard(
    provider="anthropic",
    model="claude-sonnet-4-6",
    input_per_mtok=3.00,
    cache_write_5m_per_mtok=3.75,
    cache_write_1h_per_mtok=6.00,
    cache_read_per_mtok=0.30,
    notes="Anthropic Messages reference rates for Claude Sonnet 4.6.",
)

OPENAI_GPT_41 = PriceCard(
    provider="openai",
    model="gpt-4.1",
    input_per_mtok=2.00,
    cache_write_5m_per_mtok=2.00,
    cache_write_1h_per_mtok=2.00,
    cache_read_per_mtok=0.50,
    notes=(
        "OpenAI Responses reference rates for GPT-4.1. Cached input is billed "
        "at the cached-input rate. This card does not apply a write premium."
    ),
)

BEDROCK_SONNET_46 = PriceCard(
    provider="bedrock",
    model="anthropic.claude-sonnet-4-6",
    input_per_mtok=3.00,
    cache_write_5m_per_mtok=3.75,
    cache_write_1h_per_mtok=6.00,
    cache_read_per_mtok=0.30,
    notes="Amazon Bedrock reference rates for Claude Sonnet 4.6.",
)

PRICE_CARDS = {
    "anthropic": ANTHROPIC_SONNET_46,
    "openai": OPENAI_GPT_41,
    "bedrock": BEDROCK_SONNET_46,
}


def cost_usd(
    card: PriceCard,
    *,
    uncached_tokens: int,
    cache_write_tokens: int,
    cache_read_tokens: int,
    ttl: str = "5m",
) -> float:
    write_rate = (
        card.cache_write_1h_per_mtok if ttl == "1h" else card.cache_write_5m_per_mtok
    )
    total = (
        uncached_tokens * card.input_per_mtok
        + cache_write_tokens * write_rate
        + cache_read_tokens * card.cache_read_per_mtok
    )
    return total / 1_000_000.0
