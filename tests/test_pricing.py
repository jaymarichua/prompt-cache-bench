from prompt_cache_bench.pricing import ANTHROPIC_SONNET_46, OPENAI_GPT_41, cost_usd


def test_reference_rates_are_labeled_and_ordered():
    assert ANTHROPIC_SONNET_46.cache_read_per_mtok < ANTHROPIC_SONNET_46.input_per_mtok
    assert ANTHROPIC_SONNET_46.cache_write_5m_per_mtok > ANTHROPIC_SONNET_46.input_per_mtok
    assert OPENAI_GPT_41.cache_read_per_mtok < OPENAI_GPT_41.input_per_mtok
    uncached = cost_usd(
        ANTHROPIC_SONNET_46,
        uncached_tokens=1_000_000,
        cache_write_tokens=0,
        cache_read_tokens=0,
    )
    cached = cost_usd(
        ANTHROPIC_SONNET_46,
        uncached_tokens=0,
        cache_write_tokens=0,
        cache_read_tokens=1_000_000,
    )
    assert uncached == 3.00
    assert cached == 0.30
