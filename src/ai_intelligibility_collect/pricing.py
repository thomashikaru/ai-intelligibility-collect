"""usd(model_key, usage) -> float, using data/registry/models.yaml list prices.

Cache pricing has two regimes:

* **Explicit vendor prices.** A registry row may carry `cached_input_per_mtok` and
  `cache_write_per_mtok` (OpenAI, Google, Z.ai, DeepSeek rows do); those are used
  directly, TTL-independent.
* **Anthropic's multiplier convention**, the fallback when the explicit fields are
  absent: cache reads at 0.1x the input rate, cache writes at **1.25x for a 5-minute
  TTL and 2x for a 1-hour TTL**. The TTL distinction matters rather than being a
  detail: pricing 1-hour writes at 1.25x would understate the ledger by 37.5% of the
  cache-write line. Under Pi, Anthropic cache writes default to the 5-minute TTL, so
  the Pi harness passes cache_write_ttl="5m".

Usage dicts from `ai_intelligibility_collect.backends.base.normalize_usage` carry the
per-TTL split when the API reported one; when only the aggregate is available,
`cache_write_ttl` decides the rate. Verified on 2026-08-20 against a backend's own
reported cost.
"""
from __future__ import annotations

from .config import ModelRegistry, load_model_registry

CACHE_WRITE_MULTIPLIER_5M = 1.25
CACHE_WRITE_MULTIPLIER_1H = 2.0
CACHE_READ_MULTIPLIER = 0.1
_MTOK = 1_000_000

_registry_cache: ModelRegistry | None = None


def reset_cache() -> None:
    """Forget the cached registry (after the active configuration changes)."""
    global _registry_cache
    _registry_cache = None


def _default_registry() -> ModelRegistry:
    global _registry_cache
    if _registry_cache is None:
        _registry_cache = load_model_registry()
    return _registry_cache


def usd(
    model_key: str,
    usage: dict,
    registry: ModelRegistry | None = None,
    cache_write_ttl: str = "1h",
) -> float:
    """List-price USD cost for one usage dict.

    Accepts the Messages-API usage shape (input_tokens, output_tokens,
    cache_creation_input_tokens, cache_read_input_tokens, and the per-TTL
    cache_creation_{5m,1h}_input_tokens that normalize_usage adds) or the camel-case
    `modelUsage` shape (inputTokens, outputTokens, cacheCreationInputTokens,
    cacheReadInputTokens). Missing keys default to 0.

    `cache_write_ttl` ("1h" or "5m") only applies to cache-creation tokens that arrived
    without a TTL breakdown. It defaults to "1h", the higher of the two rates; pass "5m"
    for a caller that uses the default TTL (the Pi backend does).
    """
    registry = registry or _default_registry()
    entry = registry[model_key]

    input_tokens = usage.get("input_tokens", usage.get("inputTokens", 0)) or 0
    output_tokens = usage.get("output_tokens", usage.get("outputTokens", 0)) or 0
    cache_read = usage.get("cache_read_input_tokens", usage.get("cacheReadInputTokens", 0)) or 0

    cache_write_total = (
        usage.get("cache_creation_input_tokens", usage.get("cacheCreationInputTokens", 0)) or 0
    )
    write_5m = usage.get("cache_creation_5m_input_tokens", 0) or 0
    write_1h = usage.get("cache_creation_1h_input_tokens", 0) or 0
    # Anything the API did not break down by TTL is billed at the caller's stated rate.
    unattributed = max(cache_write_total - write_5m - write_1h, 0)
    if cache_write_ttl == "5m":
        write_5m += unattributed
    else:
        write_1h += unattributed

    if entry.cache_write_per_mtok is not None:
        # Explicit vendor write price: flat, whatever the TTL split said.
        write_cost = (write_5m + write_1h) * entry.cache_write_per_mtok
    else:
        write_cost = (
            write_5m * entry.input_per_mtok * CACHE_WRITE_MULTIPLIER_5M
            + write_1h * entry.input_per_mtok * CACHE_WRITE_MULTIPLIER_1H
        )
    read_rate = (
        entry.cached_input_per_mtok
        if entry.cached_input_per_mtok is not None
        else entry.input_per_mtok * CACHE_READ_MULTIPLIER
    )

    cost_per_tok = (
        input_tokens * entry.input_per_mtok
        + output_tokens * entry.output_per_mtok
        + write_cost
        + cache_read * read_rate
    )
    return cost_per_tok / _MTOK


def registry_key_for_api_id(api_id: str, registry: ModelRegistry | None = None) -> str | None:
    """Map an API model id back to a registry key.

    `modelUsage` keys are sometimes dated (`claude-haiku-4-5-20251001`) where the registry
    holds the alias, so an exact match is tried first and then a longest-prefix match.
    """
    registry = registry or _default_registry()
    for key, entry in registry.models.items():
        if entry.api_id == api_id:
            return key
    candidates = [
        (len(entry.api_id), key)
        for key, entry in registry.models.items()
        if api_id.startswith(entry.api_id)
    ]
    return max(candidates)[1] if candidates else None


def usd_from_model_usage(
    model_usage: dict,
    registry: ModelRegistry | None = None,
    fallback_model_key: str | None = None,
    cache_write_ttl: str = "1h",
) -> float:
    """Cost of a call from its `modelUsage` map ({api_id: usage}), priced per model.

    Each key is priced with its own model's rates, so a call that used more than one
    model is charged correctly. Unknown model ids fall back to `fallback_model_key`
    (normally the run's subject model) rather than being silently dropped.
    """
    registry = registry or _default_registry()
    total = 0.0
    for api_id, usage in (model_usage or {}).items():
        key = registry_key_for_api_id(api_id, registry) or fallback_model_key
        if key is None:
            continue
        total += usd(key, usage, registry=registry, cache_write_ttl=cache_write_ttl)
    return total


def usd_with_cli_estimate(
    model_key: str,
    usage: dict,
    cli_cost_usd: float | None,
    registry: ModelRegistry | None = None,
) -> dict:
    """Our independent list-price computation alongside the backend's own reported
    cost, for cross-checking."""
    return {
        "computed_usd": usd(model_key, usage, registry=registry),
        "cli_reported_usd": cli_cost_usd,
    }
