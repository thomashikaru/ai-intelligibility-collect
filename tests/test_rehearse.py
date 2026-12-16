"""The whole pipeline against the stub model, through the real agent ($0).

Runs only where the pinned agent is installed (`aic install-agent`, or `AIC_PI_BIN`);
skipped otherwise. The code setting is rehearsed too on macOS (it runs `aic canary`
first if this machine has no attestation): `pytest -m pi`.
"""
from __future__ import annotations

import platform

import pytest

from ai_intelligibility_collect.backends import agent, providers
from ai_intelligibility_collect.backends.base import BackendError


def _pinned_agent() -> str | None:
    """The agent's path, found before the tests move the state and cache folders."""
    try:
        if providers.pi_version() == providers.load_provider_registry().pi_version_pin:
            return str(agent.pi_executable())
    except (BackendError, OSError):
        pass
    return None


PI = _pinned_agent()

pytestmark = [
    pytest.mark.pi,
    pytest.mark.skipif(PI is None, reason="the pinned agent is not installed"),
]


@pytest.fixture(autouse=True)
def _use_the_found_agent(monkeypatch):
    monkeypatch.setenv(agent.PI_BIN_ENV, PI or "")


def test_chat_and_essay_rehearsal_passes():
    from ai_intelligibility_collect import rehearse
    lines: list[str] = []
    assert rehearse.run(code=False, out=lines.append) == 0, "\n".join(lines)


@pytest.mark.macos
@pytest.mark.skipif(platform.system() != "Darwin", reason="the code setting is macOS only")
def test_the_code_rehearsal_passes_too():
    from ai_intelligibility_collect import rehearse
    lines: list[str] = []
    assert rehearse.run(code=True, routes=True, out=lines.append) == 0, "\n".join(lines)
