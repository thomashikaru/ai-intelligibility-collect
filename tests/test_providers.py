"""Backend resolution tests: generated Pi config, key preflight, spec wiring."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import ai_intelligibility_collect.backends.providers as providers_mod
from ai_intelligibility_collect.backends.base import BackendError
from ai_intelligibility_collect.backends.pi import PiSession
from ai_intelligibility_collect.backends.providers import (
    MAX_TOKENS_DEFAULT,
    MissingProviderKey,
    build_models_json,
    build_settings_json,
    resolve_backend,
)
from ai_intelligibility_collect.config import load_model_registry, load_provider_registry

REGISTRY = load_model_registry()
PROVIDERS = load_provider_registry()


# --- generated config ------------------------------------------------------------------

def test_settings_disable_compaction_and_retries():
    settings = build_settings_json()
    assert settings["compaction"]["enabled"] is False
    assert settings["retry"]["enabled"] is False
    assert settings["enableInstallTelemetry"] is False


def test_models_json_defines_every_registry_model_with_costs_zeroed():
    models = build_models_json(REGISTRY, PROVIDERS, "http://proxy", "token")
    defined = {
        m["id"]
        for prov in models["providers"].values()
        for m in prov["models"]
    }
    # Base models are not driven through Pi, so they are not in its config.
    assert defined == {e.api_id for e in REGISTRY.models.values()
                       if PROVIDERS[e.provider].api != "text-completions"}
    for prov in models["providers"].values():
        assert prov["apiKey"] == "token"
        for m in prov["models"]:
            assert m["cost"] == {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}


def test_models_json_base_urls_point_at_the_proxy():
    models = build_models_json(REGISTRY, PROVIDERS, "http://127.0.0.1:9999", "t")
    assert (models["providers"]["bedrock-anthropic"]["baseUrl"]
            == "http://127.0.0.1:9999/bedrock-anthropic")
    assert models["providers"]["stub"]["baseUrl"] == "http://127.0.0.1:9999/stub"


def test_models_json_applies_the_output_cap_and_context_windows():
    models = build_models_json(REGISTRY, PROVIDERS, "http://proxy", "t")

    def find(prov, api_id):
        return next(m for m in models["providers"][prov]["models"] if m["id"] == api_id)

    # 32k max output for subjects.
    assert find("bedrock-openai", "us.openai.gpt-5.6-sol")["maxTokens"] == MAX_TOKENS_DEFAULT
    assert find("bedrock-anthropic", "us.anthropic.claude-fable-5")["maxTokens"] == MAX_TOKENS_DEFAULT
    assert find("bedrock-zai", "zai.glm-5")["maxTokens"] == MAX_TOKENS_DEFAULT

    # Context windows are tier guards, per route.
    assert find("bedrock-anthropic", "us.anthropic.claude-opus-5")["contextWindow"] == 200000
    assert find("bedrock-openai", "us.openai.gpt-5.6-luna")["contextWindow"] == 272000
    assert find("bedrock-moonshot", "moonshotai.kimi-k2.5")["contextWindow"] == 262143

    # The direct OpenRouter routes speak OpenRouter's reasoning format.
    from ai_intelligibility_collect.config import load_model_registry
    direct = build_models_json(load_model_registry(route="direct"), PROVIDERS, "http://p", "t")
    assert direct["providers"]["openrouter-zai"]["compat"]["thinkingFormat"] == "openrouter"


def test_the_bedrock_converse_provider_entry_is_whole():
    """What Pi is actually handed for the Claude models. The three fields that
    make the design work are the proxy base URL, the run token standing in for the AWS
    bearer credential, and the dialect."""
    models = build_models_json(REGISTRY, PROVIDERS, "http://127.0.0.1:7777", "aic-run-token")
    entry = models["providers"]["bedrock-anthropic"]

    assert entry["api"] == "bedrock-converse-stream"
    assert entry["baseUrl"] == "http://127.0.0.1:7777/bedrock-anthropic"
    # Pi's Bedrock provider sends this as `Authorization: Bearer <token>`, which is what
    # the proxy checks and then replaces with the real key. The Pi process never holds a
    # credential.
    assert entry["apiKey"] == "aic-run-token"
    # The pricing module is the one cost authority; Pi's own accounting is zeroed.
    for m in entry["models"]:
        assert m["cost"] == {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
        assert m["reasoning"] is True

    served = {m["name"] for m in entry["models"]}
    assert served == {"sonnet-5", "opus-5", "opus-5-5", "fable-5", "human-sim", "smoke"}


def test_the_bedrock_claude_rows_carry_no_adaptive_thinking_compat():
    """`forceAdaptiveThinking` belongs to the anthropic-messages dialect. On
    bedrock-converse-stream pi-ai picks adaptive thinking off the model id itself, so the
    flag would be unused config here, and unused config that looks essential is worse
    than none. The direct route, which does speak anthropic-messages, carries it."""
    models = build_models_json(REGISTRY, PROVIDERS, "http://proxy", "t")

    for m in models["providers"]["bedrock-anthropic"]["models"]:
        assert "compat" not in m, m["id"]
        # What pi-ai actually matches on: the id must still name the generation.
        assert m["id"].startswith("us.anthropic.claude-")

    from ai_intelligibility_collect.config import load_model_registry
    direct = build_models_json(load_model_registry(route="direct"), PROVIDERS, "http://p", "t")
    rows = {m["name"]: m for m in direct["providers"]["anthropic"]["models"]}
    assert rows["opus-5"]["compat"]["forceAdaptiveThinking"] is True
    assert "compat" not in rows["smoke"]


# --- resolution ------------------------------------------------------------------------

def test_unknown_backend_is_refused(tmp_path):
    with pytest.raises(BackendError):
        resolve_backend("messages_api", run_dir=tmp_path, subject=REGISTRY["smoke"])


def test_missing_key_is_a_preflight_error(tmp_path, monkeypatch, pinned_pi):
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    with pytest.raises(MissingProviderKey) as exc:
        resolve_backend("pi", run_dir=tmp_path, subject=REGISTRY["gpt-5-6-luna"],
                        entries=(REGISTRY["gpt-5-6-luna"],), registry=REGISTRY,
                        providers=PROVIDERS)
    assert "AWS_BEARER_TOKEN_BEDROCK" in str(exc.value)


def test_one_missing_key_is_reported_once_however_many_providers_share_it(
        tmp_path, monkeypatch, pinned_pi):
    """Four Bedrock providers read the same env var. Reporting per provider would
    tell the user four times about one export they have to do once."""
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    entries = tuple(REGISTRY[k] for k in
                    ("sonnet-5", "gpt-5-6-luna", "glm-5", "kimi-k2-5", "human-sim"))
    with pytest.raises(MissingProviderKey) as exc:
        resolve_backend("pi", run_dir=tmp_path, subject=entries[0], entries=entries,
                        registry=REGISTRY, providers=PROVIDERS)
    message = str(exc.value)
    assert message.count("AWS_BEARER_TOKEN_BEDROCK") == 1
    # …and it still says which models wanted it.
    for key in ("sonnet-5", "glm-5", "kimi-k2-5"):
        assert key in message


def test_version_pin_mismatch_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(providers_mod, "pi_version", lambda: "0.0.1")
    monkeypatch.delenv(providers_mod.PIN_OVERRIDE_ENV, raising=False)
    with pytest.raises(BackendError) as exc:
        resolve_backend("pi", run_dir=tmp_path, subject=REGISTRY["stub"],
                        entries=(REGISTRY["stub"],), registry=REGISTRY,
                        providers=PROVIDERS)
    assert PROVIDERS.pi_version_pin in str(exc.value)


def test_pin_override_env_admits_the_installed_version(tmp_path, monkeypatch):
    monkeypatch.setattr(providers_mod, "pi_version", lambda: "0.0.1")
    monkeypatch.setattr(providers_mod, "pi_version_line", lambda: "pi 0.0.1")
    monkeypatch.setenv(providers_mod.PIN_OVERRIDE_ENV, "0.0.1")
    spec = resolve_backend("pi", run_dir=tmp_path, subject=REGISTRY["stub"],
                           entries=(REGISTRY["stub"],), registry=REGISTRY,
                           providers=PROVIDERS)
    try:
        assert spec.request_meta()["pin_overridden"] is True
    finally:
        spec.close()


# --- the run-scoped Pi spec ------------------------------------------------------------

@pytest.fixture()
def pi_spec(tmp_path, pinned_pi):
    spec = resolve_backend("pi", run_dir=tmp_path, subject=REGISTRY["stub"],
                           entries=(REGISTRY["stub"],), registry=REGISTRY,
                           providers=PROVIDERS)
    yield spec
    spec.close()


def test_pi_spec_materializes_the_agent_dir(pi_spec, tmp_path):
    settings = json.loads((tmp_path / "pi_agent" / "settings.json").read_text())
    assert settings["compaction"]["enabled"] is False
    models = json.loads((tmp_path / "pi_agent" / "models.json").read_text())
    assert f":{pi_spec.proxy.port}/" in models["providers"]["stub"]["baseUrl"]
    assert models["providers"]["stub"]["apiKey"] == pi_spec.run_token
    assert (tmp_path / "pi_sessions").is_dir()


def test_a_relative_run_dir_still_reaches_pi_as_absolute_paths(tmp_path, monkeypatch,
                                                               pinned_pi):
    """Regression: PI_CODING_AGENT_DIR and the session dir travel to the Pi
    subprocess as strings while its cwd is the run's own cwd/, so a relative runs-root
    made Pi miss the generated context entirely and fall back to its defaults —
    'Unknown provider "bedrock-anthropic"' on every cell, before any request egressed."""
    monkeypatch.chdir(tmp_path)
    spec = resolve_backend("pi", run_dir=Path("rel-runs/r1"),
                           subject=REGISTRY["stub"],
                           entries=(REGISTRY["stub"],), registry=REGISTRY,
                           providers=PROVIDERS)
    try:
        agent_dir = Path(spec.runtime.env_overrides["PI_CODING_AGENT_DIR"])
        assert agent_dir.is_absolute()
        assert (agent_dir / "models.json").is_file()
        assert spec.runtime.session_dir.is_absolute()
        assert spec.runtime.run_dir == (tmp_path / "rel-runs/r1").resolve()
    finally:
        spec.close()


def test_pi_spec_proxy_is_live_and_token_gated(pi_spec):
    resp = httpx.post(f"{pi_spec.proxy.base_url}/stub/x",
                      headers={"authorization": "Bearer wrong"}, timeout=5)
    assert resp.status_code == 403


def test_pi_spec_names_follow_the_subject_provider(pi_spec):
    assert pi_spec.assistant_name == "Stub"
    assert pi_spec.vendor_name == "Stub Labs"
    assert pi_spec.provider_key == "stub"
    assert pi_spec.cache_write_ttl == "5m"
    assert pi_spec.session_log_prefix == "pi_session"
    assert pi_spec.auth_mode == "api_key"


def test_pi_spec_request_meta_hashes_are_stable_across_runs(tmp_path, pinned_pi):
    spec_a = resolve_backend("pi", run_dir=tmp_path / "a", subject=REGISTRY["stub"],
                             entries=(REGISTRY["stub"],), registry=REGISTRY,
                             providers=PROVIDERS)
    spec_b = resolve_backend("pi", run_dir=tmp_path / "b", subject=REGISTRY["stub"],
                             entries=(REGISTRY["stub"],), registry=REGISTRY,
                             providers=PROVIDERS)
    try:
        # Different ports and run tokens, same registry state -> same recorded hashes.
        assert spec_a.run_token != spec_b.run_token
        assert spec_a.models_sha256 == spec_b.models_sha256
        assert spec_a.settings_sha256 == spec_b.settings_sha256
    finally:
        spec_a.close()
        spec_b.close()


def test_pi_spec_session_factory_roles(pi_spec, tmp_path):
    subject_factory = pi_spec.session_factory(REGISTRY["stub"], "chat", "subject")
    session = subject_factory(model_api_id="stub-model",
                              system_prompt="hi", cwd=tmp_path / "cwd", tools="",
                              max_budget_usd=1.0, effort="low")  # legacy kwargs ignored
    assert isinstance(session, PiSession)
    assert session.thinking == "medium" and session.tools_enabled is False

    sim_factory = pi_spec.session_factory(REGISTRY["stub"], "chat", "human_sim")
    sim = sim_factory(model_api_id="stub-model", system_prompt="persona",
                      cwd=tmp_path / "cwd2", tools="")
    assert sim.thinking == "off"  # the simulator never thinks

    code_factory = pi_spec.session_factory(REGISTRY["stub"], "code", "subject")
    agent = code_factory(model_api_id="stub-model", system_prompt=None,
                         cwd=tmp_path / "ws", tools=None,
                         disallowed_tools=("Workflow",), permission_mode="x",
                         dangerously_skip_permissions=True, settings_file=None,
                         timeout_s=60)
    assert agent.tools_enabled is True
    assert agent.system_prompt is None
    assert agent.timeout_s == 60


def test_the_sandbox_prefix_reaches_every_session_the_run_makes(tmp_path, pinned_pi):
    """The subject and the simulator share one runtime, so the sandbox prefix the resolver
    is handed covers both: there is one pi process tree per run and one profile on it."""
    prefix = ("/usr/bin/sandbox-exec", "-f", str(tmp_path / "sandbox_macos.sb"))
    spec = resolve_backend("pi", run_dir=tmp_path, subject=REGISTRY["stub"],
                           entries=(REGISTRY["stub"],), registry=REGISTRY,
                           providers=PROVIDERS, command_prefix=prefix)
    try:
        assert spec.runtime.command_prefix == prefix
        assert spec.request_meta()["command_prefix"] == list(prefix)
        for role in ("subject", "human_sim"):
            session = spec.session_factory(REGISTRY["stub"], "code", role)(
                model_api_id="stub-model", cwd=tmp_path / role,
            )
            assert session._build_command(True, "hi")[:3] == list(prefix)
    finally:
        spec.close()


def test_an_unsandboxed_run_gets_no_prefix(pi_spec, tmp_path):
    assert pi_spec.runtime.command_prefix == ()
    session = pi_spec.session_factory(REGISTRY["stub"], "chat", "subject")(
        model_api_id="stub-model", cwd=tmp_path / "ws",
    )
    from ai_intelligibility_collect.backends.agent import pi_executable
    assert session._build_command(True, "hi")[0] == pi_executable()


def test_pi_spec_strips_provider_keys_from_the_subprocess_env(pi_spec, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "ABSK-secret")
    env = pi_spec.runtime.subprocess_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert "AWS_BEARER_TOKEN_BEDROCK" not in env
    assert env["PI_OFFLINE"] == "1"
    assert env["PI_CODING_AGENT_DIR"] == str(pi_spec.runtime.agent_dir)
    assert "PI_CACHE_RETENTION" not in env  # never inherit the user's setting


def test_pi_spec_strips_the_whole_aws_family_then_sets_the_one_flag_it_owns(
        pi_spec, monkeypatch):
    """Any ambient AWS_* variable can change whose account pays or where the call goes:
    a profile or access keys would replace the run token with the user's own
    credentials, a region would move out from under the `us.` profiles, and
    AWS_BEDROCK_SKIP_AUTH would stop Pi presenting the run token at all."""
    for var in ("AWS_PROFILE", "AWS_REGION", "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
                "AWS_BEDROCK_SKIP_AUTH", "AWS_CONTAINER_CREDENTIALS_FULL_URI"):
        monkeypatch.setenv(var, "user-value")
    env = pi_spec.runtime.subprocess_env()
    assert not [v for v in env if v.startswith("AWS_") and v != "AWS_BEDROCK_FORCE_HTTP1"]
    # Stripping happens before the overrides, so the one AWS variable the harness owns
    # survives: the SDK defaults to HTTP/2, which the key proxy does not speak.
    assert env["AWS_BEDROCK_FORCE_HTTP1"] == "1"


def test_pi_spec_close_stops_the_proxy(tmp_path, pinned_pi):
    spec = resolve_backend("pi", run_dir=tmp_path, subject=REGISTRY["stub"],
                           entries=(REGISTRY["stub"],), registry=REGISTRY,
                           providers=PROVIDERS)
    base = spec.proxy.base_url
    spec.close()
    with pytest.raises(httpx.HTTPError):
        httpx.get(f"{base}/stub/x", timeout=1)
