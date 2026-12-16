"""Shared fixtures.

Every test runs with its own state and cache folders (AIC_HOME), so none can read or
append to your real spend ledger or sandbox attestation, and with no aic.yaml active.
"""
from __future__ import annotations

import pytest

from ai_intelligibility_collect.config import ModelEntry, ModelRegistry

FIXED_PRICES = {
    # key: (api_id, input $/MTok, output $/MTok, role)
    "smoke": ("claude-haiku-4-5", 1.0, 5.0, "test"),
    "human-sim": ("claude-sonnet-4-6", 3.0, 15.0, "human_sim"),
    "sonnet-4-5": ("claude-sonnet-4-5", 3.0, 15.0, "subject"),
}


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("aic-home")
    monkeypatch.setenv("AIC_HOME", str(home))
    from ai_intelligibility_collect import config
    config.activate(None)
    yield home
    config.activate(None)


@pytest.fixture(scope="session")
def fixed_price_registry() -> ModelRegistry:
    """Anthropic list prices with no explicit cache prices, so the pricing module's
    multiplier convention (0.1x reads, 1.25x/2x writes by TTL) applies. Tests that
    cross-check recorded costs use it so they test the arithmetic, not whether the
    packaged registry's prices have moved."""
    return ModelRegistry(models={
        key: ModelEntry(key=key, api_id=api_id, provider="anthropic",
                        input_per_mtok=inp, output_per_mtok=out, role=role)
        for key, (api_id, inp, out, role) in FIXED_PRICES.items()
    })


class FakeSpec:
    """A stand-in for the resolved backend, for harness tests that script their own
    sessions: it names the run's provider and versions and never starts a process."""

    backend = "pi"
    cache_write_ttl = "1h"
    session_log_prefix = "pi_session"
    assistant_name = "Claude"
    vendor_name = "Anthropic"
    provider_key = "anthropic"
    tool_version = "pi test / pi-ai test / node test"
    auth_mode = "api_key"
    thinking_label = "medium (nominal; per-model thinkingLevelMap)"

    def __init__(self, *args, **kwargs) -> None:
        self.command_prefix = kwargs.get("command_prefix", ())

    def session_factory(self, entry, setting, role):
        def factory(**kwargs):
            raise AssertionError(f"FakeSpec cannot build a real {role} session; "
                                 "the test must inject one")
        return factory

    def request_meta(self) -> dict:
        return {"tool_version": self.tool_version}

    def close(self) -> None:
        pass


@pytest.fixture
def fake_backend(monkeypatch):
    """Harness modules resolve their backend to `FakeSpec`."""
    from ai_intelligibility_collect.harness import chat, code, essay
    for mod in (chat, code, essay):
        monkeypatch.setattr(mod, "resolve_backend", FakeSpec)
    return FakeSpec


@pytest.fixture
def pinned_pi(monkeypatch):
    """Unit tests must not depend on the pi binary or its installed version."""
    from ai_intelligibility_collect.backends import providers as providers_mod
    pin = providers_mod.load_provider_registry().pi_version_pin
    monkeypatch.setattr(providers_mod, "pi_version", lambda: pin)
    monkeypatch.setattr(providers_mod, "pi_version_line",
                        lambda: f"pi {pin} / pi-ai x / node y")
