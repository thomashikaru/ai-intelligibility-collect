import pytest

from ai_intelligibility_collect.pricing import (
    registry_key_for_api_id,
    usd,
    usd_from_model_usage,
    usd_with_cli_estimate,
)


def test_usd_messages_api_shape(fixed_price_registry):
    # sonnet-4-5: $3/$15 per Mtok
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    cost = usd("sonnet-4-5", usage, registry=fixed_price_registry)
    assert cost == 18.0  # 3 + 15


def test_usd_cli_modelusage_shape(fixed_price_registry):
    # opus-5 on Bedrock: $5.50/$27.50 per Mtok; camelCase keys, as in `modelUsage`
    usage = {"inputTokens": 1_000_000, "outputTokens": 1_000_000}
    cost = usd("opus-5", usage)
    assert cost == pytest.approx(33.0)


def test_usd_cache_multipliers_by_ttl(fixed_price_registry):
    """Cache writes bill at 1.25x input for a 5-minute TTL and 2x for a 1-hour TTL;
    reads at 0.1x. Exercised on `sonnet-4-5`, a fixed-price test row at $3/$15 that still
    uses the multiplier convention — the Bedrock rows all carry explicit cache prices, so
    the TTL distinction does not reach them."""
    reads_and_writes = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
    }
    assert usd("sonnet-4-5", reads_and_writes, cache_write_ttl="5m", registry=fixed_price_registry) == 3.0 * 1.25 + 3.0 * 0.1
    assert usd("sonnet-4-5", reads_and_writes, cache_write_ttl="1h", registry=fixed_price_registry) == 3.0 * 2.0 + 3.0 * 0.1


def test_usd_defaults_to_the_one_hour_write_rate(fixed_price_registry):
    """The earliest runs set ttl: "1h" on their cache breakpoints, so for a row on the
    multiplier convention an unqualified cache write must not be priced at the 5-minute
    rate."""
    usage = {"cache_creation_input_tokens": 1_000_000}
    assert usd("sonnet-4-5", usage, registry=fixed_price_registry) == usd("sonnet-4-5", usage, cache_write_ttl="1h", registry=fixed_price_registry)


def test_usd_uses_the_per_ttl_split_when_the_api_reports_one(fixed_price_registry):
    """A reported breakdown outranks the cache_write_ttl fallback."""
    usage = {
        "cache_creation_input_tokens": 1_000_000,
        "cache_creation_5m_input_tokens": 400_000,
        "cache_creation_1h_input_tokens": 600_000,
    }
    expected = 3.0 * (0.4 * 1.25 + 0.6 * 2.0)
    assert usd("sonnet-4-5", usage, cache_write_ttl="5m", registry=fixed_price_registry) == pytest.approx(expected)
    assert usd("sonnet-4-5", usage, cache_write_ttl="1h", registry=fixed_price_registry) == pytest.approx(expected)


def test_an_explicit_write_price_is_flat_across_ttls():
    """A row that states its own cache-write price says what the route charges, so the
    TTL argument must not move it. Every Bedrock row is in this regime, and Pi writes
    5-minute entries there anyway."""
    usage = {
        "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
    }
    # sonnet-5 on the us. profile: 3.30 in, 0.33 cache read, 4.125 cache write.
    expected = 4.125 + 0.33
    assert usd("sonnet-5", usage, cache_write_ttl="5m") == pytest.approx(expected)
    assert usd("sonnet-5", usage, cache_write_ttl="1h") == pytest.approx(expected)


def test_a_no_cache_route_gets_no_cache_discount():
    """GLM and Kimi have no prompt caching on Bedrock, so cache-read tokens — should the
    route ever report any — bill at the full input rate and writes at nothing. Encoded in
    the registry rather than left to the Anthropic fallback, which would invent a 10x
    discount."""
    context = {"input_tokens": 1_000_000}
    as_cache_read = {"cache_read_input_tokens": 1_000_000}
    for key in ("glm-5", "kimi-k2-5"):
        assert usd(key, as_cache_read) == pytest.approx(usd(key, context))
        assert usd(key, {"cache_creation_input_tokens": 1_000_000}) == 0.0


def test_usd_matches_the_cli_cost_on_a_real_call(fixed_price_registry):
    """Regression guard from an early integration run: a human-sim turn the CLI
    priced at $0.007887 (3 input, 112 output, 1033 one-hour cache-write tokens on
    claude-sonnet-4-6 at $3/$15). The 1.25x rate would have produced $0.005565.

    Priced at an earlier registry: `human-sim` now names a Bedrock row on the `us.`
    profile, and this figure came from Anthropic's own billing in 2026-08."""
    usage = {
        "input_tokens": 3,
        "output_tokens": 112,
        "cache_creation_input_tokens": 1033,
        "cache_creation_1h_input_tokens": 1033,
        "cache_read_input_tokens": 0,
    }
    assert usd("human-sim", usage, registry=fixed_price_registry) == pytest.approx(
        0.007887, abs=1e-9)


def test_usd_missing_keys_default_zero(fixed_price_registry):
    assert usd("sonnet-4-5", {}, registry=fixed_price_registry) == 0.0


def test_usd_with_cli_estimate_cross_check(fixed_price_registry):
    usage = {"input_tokens": 1000, "output_tokens": 1000}
    result = usd_with_cli_estimate("sonnet-4-5", usage, cli_cost_usd=0.018, registry=fixed_price_registry)
    assert result["cli_reported_usd"] == 0.018
    assert abs(result["computed_usd"] - 0.018) < 1e-6


def test_registry_key_for_api_id_handles_aliases_and_dated_ids(fixed_price_registry):
    # Bedrock ids are what the live routes report back, prefix and version included.
    assert registry_key_for_api_id("us.anthropic.claude-opus-5") == "opus-5"
    assert registry_key_for_api_id("zai.glm-5") == "glm-5"
    # Usage sometimes reports a dated snapshot where the registry holds the alias.
    assert registry_key_for_api_id("claude-sonnet-4-5-20250929",
                                   registry=fixed_price_registry) == "sonnet-4-5"
    assert registry_key_for_api_id("claude-nonexistent-9") is None


def test_usd_from_model_usage_prices_each_model_with_its_own_rates():
    """A subagent may run a different (cheaper) model than the subject; charging it at the
    subject's rates would misstate the code setting's cost."""
    model_usage = {
        # us. profile rates: $27.50 and $5.50 per MTok out.
        "us.anthropic.claude-opus-5": {"inputTokens": 0, "outputTokens": 1_000_000},
        "us.anthropic.claude-haiku-4-5-20251001-v1:0": {
            "inputTokens": 0, "outputTokens": 1_000_000},
    }
    assert usd_from_model_usage(model_usage) == pytest.approx(33.0)


def test_usd_from_model_usage_falls_back_for_unknown_models():
    """An unknown id must not silently drop tokens out of the ledger."""
    unknown = {"claude-something-new": {"outputTokens": 1_000_000}}
    assert usd_from_model_usage(unknown) == 0.0
    assert usd_from_model_usage(unknown, fallback_model_key="opus-5") == pytest.approx(27.5)


def test_model_usage_costing_captures_subagent_work_that_usage_misses():
    """Measured on an early integration run, turn 3: the top-level `usage` object is
    main-loop only, so costing from it understated that turn by ~40%."""
    top_level_usage = {
        "input_tokens": 114, "output_tokens": 4907,
        "cache_creation_input_tokens": 19085, "cache_creation_1h_input_tokens": 19085,
        "cache_read_input_tokens": 548668,
    }
    model_usage = {"claude-haiku-4-5": {
        "inputTokens": 325, "outputTokens": 10047,
        "cacheCreationInputTokens": 55996, "cacheReadInputTokens": 1634092,
    }}

    from_usage = usd("smoke", top_level_usage)
    from_model_usage = usd_from_model_usage(model_usage, fallback_model_key="smoke")

    assert from_model_usage > from_usage * 1.5
