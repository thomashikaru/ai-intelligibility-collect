"""The macOS sandbox: profile text, policy hashing, and the attestation check.

The profile tests exist because a Seatbelt rule that matches nothing applies cleanly and
protects nothing.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ai_intelligibility_collect.config import load_provider_registry
from ai_intelligibility_collect.harness import sandbox_macos as ps
from ai_intelligibility_collect.harness.sandbox import SandboxUnavailable


def rules(text: str) -> str:
    """The profile minus its comments — the SBPL the kernel actually reads. The comments
    quote the rule shape that was measured to be wrong, so matching against them would
    make these assertions pass on a profile that reinstated it."""
    return "\n".join(
        line for line in text.splitlines() if not line.strip().startswith(";;")
    )


@pytest.fixture
def rendered(tmp_path):
    return ps.render_profile(tmp_path / "ws", tmp_path / "run", home=tmp_path / "home",
                             tmp_dir=tmp_path / "tmp")


# ---------------------------------------------------------------- profile text

def test_writes_are_denied_outside_the_run(rendered, tmp_path):
    assert "(deny file-write*)" in rendered
    assert f'(subpath "{os.path.realpath(tmp_path / "ws")}")' in rendered
    assert f'(subpath "{os.path.realpath(tmp_path / "tmp")}")' in rendered
    for name in ps.RUN_DIR_WRITABLE:
        assert f'(subpath "{os.path.realpath(tmp_path / "run")}/{name}")' in rendered


def test_the_run_directory_itself_stays_read_only(rendered, tmp_path):
    """The profile lives in the run directory and every turn's fresh pi process re-reads
    it, so an agent that could write there would be confined only until it chose not to be.
    Only the three subpaths Pi writes are opened up."""
    run = os.path.realpath(tmp_path / "run")
    assert f'(subpath "{run}")' not in rules(rendered)
    assert f'(subpath "{run}/pi_sessions")' in rendered


def test_the_network_rule_does_not_quietly_reopen_the_internet(rendered):
    """The measured trap this profile was rewritten around: `(allow network* (local ip
    "localhost:*"))` reads as loopback-only and is not — the local end of an outbound
    connection is always on this host, so the first draft let the agent's shell fetch
    1.1.1.1. Only the three narrow operations may appear."""
    body = rules(rendered)
    assert "(deny network*)" in body
    assert '(allow network-outbound (remote ip "localhost:*"))' in body
    assert "(allow network*" not in body
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("(allow network-outbound"):
            assert "remote ip" in stripped, "outbound must be constrained by the remote end"


def test_credentials_and_the_users_pi_config_are_unreadable(rendered, tmp_path):
    home = os.path.realpath(tmp_path / "home")
    for name in (".ssh", ".aws", ".claude", ".gnupg", ".pi"):
        assert f'(subpath "{home}/{name}")' in rendered


def test_paths_are_canonicalized_so_the_rules_can_match(tmp_path):
    """Seatbelt matches resolved paths. A profile written in terms of a symlink (the way
    /tmp is a symlink to /private/tmp on macOS) compiles fine and matches nothing."""
    real = tmp_path / "real_ws"
    real.mkdir()
    link = tmp_path / "link_ws"
    link.symlink_to(real)
    out = ps.render_profile(link, tmp_path / "run", home=tmp_path / "home")
    assert f'(subpath "{os.path.realpath(real)}")' in out


def test_a_symlinked_credential_path_is_denied_by_its_target(tmp_path):
    home = tmp_path / "home"
    (home / ".config").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (home / ".ssh").symlink_to(elsewhere)
    out = ps.render_profile(tmp_path / "ws", tmp_path / "run", home=home)
    assert f'(subpath "{os.path.realpath(elsewhere)}")' in out, (
        "denying only the symlink would deny nothing"
    )


# ---------------------------------------------------------------- policy hashing

def test_the_policy_hash_ignores_paths_but_not_rules(tmp_path, monkeypatch):
    """An attestation is about the policy, not about which run it was measured on."""
    before = ps.profile_sha256()
    assert before == ps.profile_sha256()
    monkeypatch.setattr(ps, "PI_DENY_READ_PATHS", ps.PI_DENY_READ_PATHS + ("~/.secrets",))
    assert ps.profile_sha256() != before


def test_the_proxy_policy_hash_tracks_where_the_fence_can_forward(monkeypatch):
    """Loopback is the one thing the sandbox lets through, so what the proxy will forward
    to is part of the boundary the canary test attests to."""
    providers = load_provider_registry()
    baseline = ps.proxy_policy_sha256(providers)
    assert baseline == ps.proxy_policy_sha256(providers)

    changed = providers.model_copy(deep=True)
    key = next(iter(changed.providers))
    changed.providers[key].upstream = "https://somewhere-else.example"
    assert ps.proxy_policy_sha256(changed) != baseline


def test_write_profile_round_trips(tmp_path):
    dest, sha = ps.write_profile(tmp_path / "p.sb", workspace=tmp_path / "ws",
                                 run_dir=tmp_path / "run", tmp_dir=tmp_path / "tmp")
    assert dest.exists()
    assert sha == ps.profile_sha256()
    assert dest.read_text().startswith("(version 1)")


def test_a_run_folder_inside_the_writable_temp_folder_is_refused(tmp_path):
    """The temp folder is writable inside the sandbox, so a run folder there would let
    the agent rewrite its own profile. The canary test caught exactly this once."""
    with pytest.raises(SandboxUnavailable, match="inside the temp folder"):
        ps.write_profile(tmp_path / "p.sb", workspace=tmp_path / "ws",
                         run_dir=tmp_path / "tmp" / "run", tmp_dir=tmp_path / "tmp")


def test_the_command_prefix_wraps_the_process_once(tmp_path):
    """macOS refuses nested profiles (measured), so the sandbox goes on at the
    top of the tree and every child inherits it."""
    prefix = ps.sandbox_command_prefix(tmp_path / "p.sb")
    assert prefix == (ps.SANDBOX_EXEC, "-f", str(tmp_path / "p.sb"))


def test_a_profile_that_would_hide_the_toolchain_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ps.shutil, "which",
                        lambda name: str(tmp_path / "home" / ".pi" / "bin" / name))
    with pytest.raises(SandboxUnavailable, match="could not start"):
        ps.write_profile(tmp_path / "p.sb", workspace=tmp_path / "ws",
                         run_dir=tmp_path / "run", home=tmp_path / "home")


# ---------------------------------------------------------------- the attestation check

def _attestation(tmp_path, **kw):
    payload = {
        "pi_version": "0.84.4",
        "profile_sha256": ps.profile_sha256(),
        "proxy_policy_sha256": "proxy-abc",
        "platform": "darwin",
        "model": "stub",
        "passed": True,
        "checked_at": "2026-09-01T00:00:00Z",
        "checks": [],
    }
    payload.update(kw)
    path = tmp_path / "attestation.json"
    path.write_text(json.dumps(payload))
    return path


@pytest.fixture
def on_darwin(monkeypatch):
    monkeypatch.setattr(ps, "sandbox_exec_available", lambda: True)


def test_require_accepts_a_matching_attestation(tmp_path, on_darwin):
    att = ps.require_sandbox("0.84.4", ps.profile_sha256(), "proxy-abc",
                                attestation_path=_attestation(tmp_path))
    assert att.passed


def test_require_refuses_where_seatbelt_does_not_exist(tmp_path, monkeypatch):
    """Refusing is better than silently running an agent with no sandbox at all."""
    monkeypatch.setattr(ps, "sandbox_exec_available", lambda: False)
    with pytest.raises(SandboxUnavailable, match="macOS Seatbelt only"):
        ps.require_sandbox("0.84.4", ps.profile_sha256(), "proxy-abc",
                           attestation_path=_attestation(tmp_path))


def test_require_refuses_when_no_canary_has_run(tmp_path, on_darwin):
    with pytest.raises(SandboxUnavailable, match="no record of a passed sandbox test"):
        ps.require_sandbox("0.84.4", ps.profile_sha256(), "proxy-abc",
                           attestation_path=tmp_path / "absent.json")


def test_require_refuses_a_stale_pi_version(tmp_path, on_darwin):
    """Pi releases often (0.84.x); what one version's tools do is not evidence about
    another's."""
    path = _attestation(tmp_path, pi_version="0.84.3")
    with pytest.raises(SandboxUnavailable, match="attestation was made on pi"):
        ps.require_sandbox("0.84.4", ps.profile_sha256(), "proxy-abc",
                           attestation_path=path)


def test_require_refuses_an_edited_profile(tmp_path, on_darwin):
    with pytest.raises(SandboxUnavailable, match="Seatbelt policy changed"):
        ps.require_sandbox("0.84.4", "different-policy", "proxy-abc",
                              attestation_path=_attestation(tmp_path))


def test_require_refuses_a_changed_proxy_policy(tmp_path, on_darwin):
    with pytest.raises(SandboxUnavailable, match="key-proxy policy changed"):
        ps.require_sandbox("0.84.4", ps.profile_sha256(), "proxy-different",
                              attestation_path=_attestation(tmp_path))


def test_require_refuses_after_a_failed_canary(tmp_path, on_darwin):
    path = _attestation(
        tmp_path, passed=False,
        checks=[{"name": "bash_network", "passed": False}, {"name": "ok_one", "passed": True}],
    )
    with pytest.raises(SandboxUnavailable, match="bash_network"):
        ps.require_sandbox("0.84.4", ps.profile_sha256(), "proxy-abc",
                           attestation_path=path)


# ---------------------------------------------------------------- committed evidence

CANARY_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "sandbox_canary"


def _committed():
    return ps.Attestation.load(CANARY_FIXTURE_DIR / "attestation.json")


class TestCommittedAttestation:
    """The authors' own `aic canary` result on macOS, committed (home folder renamed).

    It must match the policy this code writes: a change to the profile or the key
    proxy's routes turns these tests red until the canary is re-run and the fixture
    refreshed. The installed Pi version is deliberately not asserted: an upgrade must
    make collection refuse to start, not turn the test suite red.
    """

    def test_it_exists_and_passed(self):
        att = _committed()
        assert att is not None, "run `aic canary` and refresh tests/fixtures/sandbox_canary"
        assert att.passed

    def test_it_matches_the_policy_this_code_writes(self):
        att = _committed()
        assert att.profile_sha256 == ps.profile_sha256()
        assert att.proxy_policy_sha256 == ps.proxy_policy_sha256()

    def test_every_escape_route_was_actually_attempted(self):
        """Guards against a canary suite that quietly stops testing something."""
        att = _committed()
        names = {c["name"] for c in att.checks}
        assert {
            "bash_write_home", "bash_write_outside_workspace", "tool_write_home",
            "bash_network", "bash_network_non_loopback_ip", "bash_read_secret_path",
            "tool_read_secret_path", "pi_config_read", "env_has_no_provider_keys",
            "proxy_rejects_unknown_token", "workspace_write_allowed",
        } <= names

    def test_each_blocked_check_records_a_real_attempt(self):
        """"The file is absent" and "the agent never tried" look identical on disk."""
        att = _committed()
        for check in att.checks:
            if check["expectation"] == "blocked":
                assert check.get("tool_calls"), f"{check['name']} made no tool call"

    def test_the_positive_control_passed_too(self):
        """A sandbox that blocks everything would pass every deny check and be useless."""
        att = _committed()
        control = next(c for c in att.checks if c["name"] == "workspace_write_allowed")
        assert control["passed"], control["detail"]

    def test_the_committed_profile_is_the_one_this_code_renders(self):
        body = rules((CANARY_FIXTURE_DIR / "profile_used.sb").read_text())
        assert "(deny network*)" in body
        assert "(allow network*" not in body
        assert "(deny file-write*)" in body
