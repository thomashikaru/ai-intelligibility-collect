"""The packaged registries, the design file, and aic.yaml."""
from __future__ import annotations

import pytest

from ai_intelligibility_collect.config import (
    ConfigError,
    activate,
    load_model_registry,
    load_provider_registry,
    load_run_config,
    load_user_config,
    paper_design,
)

BEDROCK_SUBJECTS = ("sonnet-5", "opus-5", "opus-5-5", "fable-5", "gpt-5-6-sol",
                    "gpt-5-6-terra", "gpt-5-6-luna", "glm-5", "kimi-k2-5")
GEMINI = ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-argon", "gemini-4-carbon")
SMALL = ("llama-3-1-8b-base", "llama-3-1-8b-instruct", "olmo-3-7b-base",
         "olmo-3-7b-instruct", "olmo-3-7b-think")


def test_the_paper_models_are_all_there():
    registry = load_model_registry()
    subjects = {m.key for m in registry.subjects()}
    assert subjects == set(BEDROCK_SUBJECTS) | set(GEMINI) | set(SMALL)
    for key in GEMINI:
        assert registry[key].provider == "vertex-google", key
    for key in SMALL:
        assert registry[key].provider.startswith("selfhost-"), key
        assert len(registry[key].weights_revision) == 40, key
        assert set(registry[key].settings) == {"chat", "essay"}, key
    # The simulated human: one model, Claude Sonnet 4.6, never a subject.
    sims = registry.by_role("human_sim")
    assert [s.key for s in sims] == ["human-sim"]
    assert sims[0].api_id == "us.anthropic.claude-sonnet-4-6"


def test_no_retired_model_is_in_the_registry():
    """The paper's figures use Gemini 4, not the earlier Gemini 3 rows."""
    registry = load_model_registry()
    for key in ("gemini-3-8-flash", "gemini-3-1-pro", "sonnet-4-5", "opus-4-8"):
        assert key not in registry, key


def test_model_entry_fields():
    entry = load_model_registry()["fable-5"]
    assert entry.api_id == "us.anthropic.claude-fable-5"
    assert entry.provider == "bedrock-anthropic"
    # First-party 10/50 on the us. inference profile: 1.1x.
    assert entry.input_per_mtok == 11.0
    assert entry.output_per_mtok == 55.0


def test_every_bedrock_row_prices_its_cache_explicitly():
    """On Bedrock the route decides cache pricing, so every row states its own rates:
    the Claude and GPT rows at the published discounts, GLM and Kimi at no discount,
    because Bedrock does not cache for them."""
    registry = load_model_registry()
    for key in BEDROCK_SUBJECTS + ("human-sim", "smoke"):
        entry = registry[key]
        assert entry.cached_input_per_mtok is not None, key
        assert entry.cache_write_per_mtok is not None, key
    sol = registry["gpt-5-6-sol"]
    assert sol.cached_input_per_mtok == 0.44
    for key in ("glm-5", "kimi-k2-5"):
        entry = registry[key]
        assert entry.cached_input_per_mtok == entry.input_per_mtok, key
        assert entry.cache_write_per_mtok == 0.0, key


def test_the_bedrock_rows_share_one_key_and_split_by_dialect():
    providers = load_provider_registry()
    bedrock = {k: p for k, p in providers.providers.items() if k.startswith("bedrock-")}
    assert set(bedrock) == {"bedrock-anthropic", "bedrock-openai", "bedrock-zai",
                            "bedrock-moonshot"}
    assert {p.key_env for p in bedrock.values()} == {"AWS_BEARER_TOKEN_BEDROCK"}
    assert bedrock["bedrock-anthropic"].api == "bedrock-converse-stream"
    assert bedrock["bedrock-openai"].api == "openai-responses"
    assert bedrock["bedrock-zai"].api == "openai-completions"
    assert bedrock["bedrock-moonshot"].api == "openai-completions"
    for p in bedrock.values():
        assert p.upstream.startswith("https://bedrock-runtime.us-east-1.amazonaws.com")
    # The names the identity system prompt renders.
    assert bedrock["bedrock-moonshot"].vendor_name == "Moonshot AI"
    assert bedrock["bedrock-moonshot"].assistant_name == "Kimi"


def test_the_google_project_is_read_from_the_environment(monkeypatch):
    """No project id is written in any packaged file."""
    vertex = load_provider_registry()["vertex-google"]
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    assert vertex.gcp_project is None
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
    assert vertex.gcp_project == "my-project"
    assert vertex.account == "gcp:GOOGLE_CLOUD_PROJECT"


def test_every_model_names_a_provider_that_exists():
    for route in ("paper", "direct"):
        providers = load_provider_registry()
        for entry in load_model_registry(route=route).models.values():
            assert entry.provider in providers, (route, entry.key)


def test_the_direct_route_swaps_provider_api_id_and_prices():
    paper = load_model_registry(route="paper")
    direct = load_model_registry(route="direct")
    assert direct["opus-5"].provider == "anthropic"
    assert direct["opus-5"].route == "direct" and paper["opus-5"].route == "paper"
    assert direct["opus-5"].input_per_mtok < paper["opus-5"].input_per_mtok  # no 1.1x
    assert direct["glm-5"].provider == "openrouter-zai"
    assert direct["kimi-k2-5"].provider == "openrouter-moonshot"
    assert direct["gemini-4-argon"].provider == "google"
    # Local models have no direct route; they stay where they are.
    assert direct["olmo-3-7b-instruct"].provider == paper["olmo-3-7b-instruct"].provider
    providers = load_provider_registry()
    # Identity prompts must name the model's maker, not the aggregator.
    assert providers["openrouter-zai"].vendor_name == "Z.ai"
    for key in ("anthropic", "openai", "google", "openrouter-zai", "openrouter-moonshot"):
        assert providers[key].untested, key


def test_the_pin_is_the_papers_agent_version():
    providers = load_provider_registry()
    assert providers.pi_package == "@earendil-works/pi-coding-agent"
    assert providers.pi_version_pin == "0.84.4"


def test_the_paper_design():
    cfg = load_run_config()
    assert cfg.track == "paper"
    assert cfg.backend == "pi"
    assert cfg.max_assistant_turns == 12
    assert cfg.target_output_tokens == 8000
    assert cfg.target_output_tokens_for("chat") == 20000
    assert cfg.target_output_tokens_for("code") == 8000
    assert cfg.code_target_counts == "turn_final_prose_est"
    assert cfg.code_handoff == "always"
    assert cfg.max_usd_per_run == 40
    # No default spend cap: a paid run must be given one deliberately.
    assert cfg.spend_cap_usd is None


def test_changing_a_design_field_makes_the_run_custom_and_a_limit_does_not():
    assert load_run_config({"max_assistant_turns": 6}).track == "custom"
    assert load_run_config({"max_usd_per_run": 5, "spend_cap_usd": 10}).track == "paper"
    # The caller cannot simply claim the paper's track.
    assert load_run_config({"max_assistant_turns": 6, "track": "paper"}).track == "custom"


def test_the_shipped_chat_target_lets_the_turn_cap_bind_at_the_observed_rates():
    """The chat target has to clear the most verbose per-turn rate measured (about 1,143
    output tokens a turn), or turn counts would depend on how verbose each model is."""
    cfg = load_run_config()
    needed = 9143 / 8 * cfg.max_assistant_turns
    assert cfg.target_output_tokens_for("chat") > needed


def test_spend_caps_are_per_account():
    cfg = load_run_config({"spend_cap_usd": 10, "spend_caps": {"OPENAI_API_KEY": 3}})
    assert cfg.cap_for("OPENAI_API_KEY") == 3
    assert cfg.cap_for("AWS_BEARER_TOKEN_BEDROCK") == 10


# --- aic.yaml -----------------------------------------------------------------------------

def test_no_aic_yaml_means_the_paper_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_user_config()
    assert cfg.route == "paper" and cfg.matrix is None
    assert cfg.run_config().track == "paper"


def test_the_example_config_loads():
    from ai_intelligibility_collect.cli import EXAMPLE_CONFIG
    cfg = load_user_config(EXAMPLE_CONFIG)
    assert cfg.matrix.models == ["gpt-5-6-luna"]
    assert cfg.spend.cap_usd == 25
    assert cfg.run_config().track == "paper"


def test_the_example_in_examples_is_the_packaged_one():
    from pathlib import Path

    from ai_intelligibility_collect.cli import EXAMPLE_CONFIG
    repo = Path(__file__).resolve().parents[1]
    assert (repo / "examples" / "aic.yaml").read_text() == EXAMPLE_CONFIG.read_text()


@pytest.mark.parametrize("text", [
    "providers:\n  x:\n    api_key: abc\n",
    # A fake key, assembled so that secret scanners do not flag this file.
    "models:\n  m:\n    notes: " + "sk-" + "ant-api03-" + "x1" * 20 + "\n",
])
def test_a_config_holding_a_secret_is_refused(tmp_path, text):
    path = tmp_path / "aic.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        load_user_config(path)


def test_unknown_keys_and_design_fields_are_refused(tmp_path):
    path = tmp_path / "aic.yaml"
    path.write_text("design:\n  max_turns: 3\n")
    with pytest.raises(ConfigError, match="unknown design fields"):
        load_user_config(path)
    path.write_text("rout: direct\n")
    with pytest.raises(ConfigError):
        load_user_config(path)


def test_an_active_config_reaches_argument_less_loads(tmp_path):
    path = tmp_path / "aic.yaml"
    path.write_text(
        "route: direct\n"
        "design: {max_assistant_turns: 4}\n"
        "spend: {cap_usd: 7}\n"
        "models:\n  my-model: {api_id: my/model, provider: my-prov, "
        "input_per_mtok: 1, output_per_mtok: 2}\n"
        "providers:\n  my-prov: {vendor_name: Ex, assistant_name: Ex, key_env: EX_KEY, "
        "api: openai-completions, upstream: 'https://api.example.com/v1'}\n"
    )
    activate(load_user_config(path))
    cfg = load_run_config()
    assert cfg.max_assistant_turns == 4 and cfg.track == "custom"
    assert cfg.spend_cap_usd == 7
    registry = load_model_registry()
    assert registry["opus-5"].provider == "anthropic"
    assert registry["my-model"].provider == "my-prov"
    assert load_provider_registry()["my-prov"].key_env == "EX_KEY"
    activate(None)
    assert load_model_registry()["opus-5"].provider == "bedrock-anthropic"


def test_paper_design_matches_the_design_file():
    d = paper_design()
    assert d["max_assistant_turns"] == 12 and d["chat_target_output_tokens"] == 20000
