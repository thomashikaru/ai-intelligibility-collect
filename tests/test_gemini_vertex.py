"""Gemini on Vertex AI: the proxy's Google login mode, the request-path handling, the
per-account spend caps and the cost split between the subject's and the simulator's
accounts. All on loopback with fake credentials; nothing here reaches Google."""
from __future__ import annotations

import csv
import json
import time

import httpx
import pytest
from test_keyproxy import FakeUpstream  # tests/ is on sys.path under pytest

from ai_intelligibility_collect import pricing
from ai_intelligibility_collect.backends import providers as P
from ai_intelligibility_collect.backends.keyproxy import (
    CredentialError,
    GcpAdcToken,
    KeyProxy,
    Route,
)
from ai_intelligibility_collect.config import (
    load_model_registry,
    load_provider_registry,
    load_run_config,
)
from ai_intelligibility_collect.harness import runner as R
from ai_intelligibility_collect.schema import RunMeta

RUN_TOKEN = "aic-test-token"
FAKE_ACCESS_TOKEN = "ya29.fake-access-token"
PROJECT = "test-project"
GEMINI_KEYS = ("gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon")
BEDROCK = "AWS_BEARER_TOKEN_BEDROCK"
GCP = "gcp:GOOGLE_CLOUD_PROJECT"


@pytest.fixture
def upstream():
    up = FakeUpstream()
    yield up
    up.stop()


def _vertex_route(upstream, token_source=lambda: FAKE_ACCESS_TOKEN) -> Route:
    return Route(name="vertex-google", upstream=f"http://127.0.0.1:{upstream.port}",
                 key=None, auth_style="gcp-adc", token_source=token_source,
                 gcp_project=PROJECT, gcp_location="global")


@pytest.fixture
def vertex_proxy(upstream, tmp_path):
    p = KeyProxy(routes={"vertex-google": _vertex_route(upstream)}, run_token=RUN_TOKEN,
                 log_path=tmp_path / "api_traffic.jsonl")
    p.start()
    yield p
    p.stop()


def _post(proxy, path, token=RUN_TOKEN):
    return httpx.post(f"{proxy.base_url}{path}", json={"contents": []},
                      headers={"x-goog-api-key": token}, timeout=10)


def _log(proxy) -> str:
    deadline = time.time() + 5
    while time.time() < deadline:
        if proxy.log_path.exists() and proxy.log_path.read_text().strip():
            return proxy.log_path.read_text()
        time.sleep(0.02)
    return ""


# ---------------------------------------------------------------- request path

@pytest.mark.parametrize("rest, expected", [
    # What the genai SDK builds in API-key mode: no project, with or without a version.
    ("publishers/google/models/gemini-4-argon:streamGenerateContent?alt=sse",
     "v1/projects/p/locations/global/publishers/google/models/gemini-4-argon"
     ":streamGenerateContent?alt=sse"),
    ("v1/publishers/google/models/m:generateContent",
     "v1/projects/p/locations/global/publishers/google/models/m:generateContent"),
    ("v1beta1/publishers/google/models/m:countTokens",
     "v1beta1/projects/p/locations/global/publishers/google/models/m:countTokens"),
    # Already a full path: left alone.
    ("v1/projects/other/locations/us/publishers/google/models/m:generateContent",
     "v1/projects/other/locations/us/publishers/google/models/m:generateContent"),
])
def test_vertex_paths_gain_the_project_and_location(rest, expected):
    route = Route(name="v", upstream="https://x", key=None, auth_style="gcp-adc",
                  gcp_project="p", gcp_location="global")
    assert route.upstream_path(rest) == expected


def test_other_routes_keep_their_paths():
    route = Route(name="o", upstream="https://x", key="k", auth_style="bearer")
    assert route.upstream_path("publishers/google/models/m") == "publishers/google/models/m"


# ---------------------------------------------------------------- the proxy

def test_the_run_token_is_swapped_for_an_access_token_and_billing_project(
        vertex_proxy, upstream):
    resp = _post(vertex_proxy, "/vertex-google/publishers/google/models/m:generateContent")
    assert resp.status_code == 200
    seen = upstream.requests[-1]
    assert seen["headers"]["authorization"] == f"Bearer {FAKE_ACCESS_TOKEN}"
    assert seen["headers"]["x-goog-user-project"] == PROJECT
    assert "x-goog-api-key" not in seen["headers"], "the run token must not travel upstream"
    assert seen["path"] == (f"/v1/projects/{PROJECT}/locations/global/publishers/google/"
                            f"models/m:generateContent")


def test_neither_token_reaches_the_log(vertex_proxy, upstream):
    _post(vertex_proxy, "/vertex-google/publishers/google/models/m:generateContent")
    logged = _log(vertex_proxy)
    assert logged
    assert FAKE_ACCESS_TOKEN not in logged
    assert RUN_TOKEN not in logged


def test_a_wrong_run_token_is_refused_before_any_credential_is_minted(upstream, tmp_path):
    minted = []

    def source():
        minted.append(1)
        return FAKE_ACCESS_TOKEN

    p = KeyProxy(routes={"vertex-google": _vertex_route(upstream, source)},
                 run_token=RUN_TOKEN, log_path=tmp_path / "log.jsonl")
    p.start()
    try:
        resp = _post(p, "/vertex-google/publishers/google/models/m:generateContent",
                     token="wrong")
    finally:
        p.stop()
    assert resp.status_code == 403
    assert upstream.requests == [] and minted == []


def test_a_failed_refresh_is_a_logged_503_and_nothing_is_forwarded(upstream, tmp_path):
    def broken():
        raise CredentialError("Google credential refresh failed (RefreshError: reauth)")

    p = KeyProxy(routes={"vertex-google": _vertex_route(upstream, broken)},
                 run_token=RUN_TOKEN, log_path=tmp_path / "log.jsonl")
    p.start()
    try:
        resp = _post(p, "/vertex-google/publishers/google/models/m:generateContent")
        logged = _log(p)
    finally:
        p.stop()
    assert resp.status_code == 503
    assert "refresh failed" in resp.text
    assert upstream.requests == []
    assert json.loads(logged.splitlines()[-1])["error"].startswith("CredentialError")


# ---------------------------------------------------------------- the token source

class FakeCreds:
    def __init__(self, valid: bool) -> None:
        self.valid = valid
        self.token = "tok-0"
        self.refresh_calls = 0

    def refresh(self, request) -> None:
        self.refresh_calls += 1
        self.token = f"tok-{self.refresh_calls}"
        self.valid = True


def test_a_valid_token_is_reused_without_a_refresh():
    creds = FakeCreds(valid=True)
    source = GcpAdcToken(loader=lambda: creds)
    assert source() == "tok-0" and source() == "tok-0"
    assert creds.refresh_calls == 0 and source.refreshes == 0


def test_an_expired_token_is_refreshed_once_then_reused():
    creds = FakeCreds(valid=False)
    source = GcpAdcToken(loader=lambda: creds)
    assert source() == "tok-1"
    assert source() == "tok-1"
    assert creds.refresh_calls == 1
    assert source.last_token == "tok-1"


def test_a_refresh_failure_becomes_a_credential_error():
    class Broken(FakeCreds):
        def refresh(self, request):
            raise RuntimeError("invalid_grant")

    source = GcpAdcToken(loader=lambda: Broken(valid=False))
    with pytest.raises(CredentialError, match="application-default login"):
        source()


# ---------------------------------------------------------------- registry and Pi config

def test_the_gemini_rows_are_vertex_subjects_at_list_price():
    registry = load_model_registry()
    providers = load_provider_registry()
    prov = providers["vertex-google"]
    assert prov.auth_style == "gcp-adc" and prov.api == "google-vertex"
    assert prov.gcp_location == "global"
    assert prov.vendor_name == "Google" and prov.assistant_name == "Gemini"
    assert {k: registry[k].api_id for k in GEMINI_KEYS} == {
        "gemini-4-argon": "gemini-4-argon",
        "gemini-4-hydrogen": "gemini-4-hydrogen",
        "gemini-4-neon": "gemini-4-neon",
        "gemini-4-carbon": "gemini-4-carbon",
    }
    # Full list prices, never the promotional ones (read 2026-11-23; Carbon's rate is
    # the one in force from 2026-12-01).
    assert (registry["gemini-4-argon"].input_per_mtok,
            registry["gemini-4-argon"].output_per_mtok) == (4.00, 20.00)
    assert {k: (registry[k].input_per_mtok, registry[k].output_per_mtok)
            for k in ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon")} == {
        "gemini-4-hydrogen": (1.50, 7.50), "gemini-4-neon": (3.00, 15.00),
        "gemini-4-carbon": (4.00, 20.00)}
    for k in GEMINI_KEYS:
        assert registry[k].pi_model_config["contextWindow"] == 200000
    assert {R.account_of(k, registry, providers) for k in GEMINI_KEYS} == {GCP}


def test_pi_gets_the_run_token_as_its_google_key_and_a_proxy_base_url():
    registry = load_model_registry()
    providers = load_provider_registry()
    models = P.build_models_json(registry, providers, "http://127.0.0.1:9", "aic-tok")
    entry = models["providers"]["vertex-google"]
    assert entry["api"] == "google-vertex"
    assert entry["apiKey"] == "aic-tok"
    assert entry["baseUrl"] == "http://127.0.0.1:9/vertex-google"
    assert {m["id"] for m in entry["models"]} == {
        "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"}


def test_google_environment_variables_never_reach_pi():
    for prefix in ("GOOGLE_", "GCLOUD_", "GEMINI_", "CLOUDSDK_", "AWS_"):
        assert prefix in P.PI_STRIP_ENV_PREFIXES


def test_gemini_pricing_charges_thinking_once_as_output():
    """Pi folds thinking tokens into `output` and reports them again as `reasoning`; the
    harness maps reasoning to thinking_tokens, which pricing must not bill a second
    time."""
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000,
             "cache_read_input_tokens": 1_000_000, "thinking_tokens": 900_000}
    assert pricing.usd("gemini-4-argon", usage) == pytest.approx(4.00 + 20.00 + 0.20)


# ---------------------------------------------------------------- the spend caps

def _meta(cell: R.Cell, usd: float, sim_usage: dict | None = None) -> RunMeta:
    totals = {"cli_reported_usd": 0.0}
    if sim_usage:
        totals["human_sim_model_usage"] = {"us.anthropic.claude-sonnet-4-6": sim_usage}
    return RunMeta(
        run_id=cell.run_id, setting=cell.setting, model_key=cell.model_key,
        model_api_id="gemini-x", human_sim_api_id="us.anthropic.claude-sonnet-4-6",
        seed_id=cell.seed_id, rep=cell.rep, status="complete", stop_cause="turn_cap",
        assistant_turns=3, total_output_tokens=100, usage_totals=totals,
        usd_estimate=usd, started_at="2026-11-09T00:00:00Z",
        finished_at="2026-11-09T00:10:00Z", harness_version="deadbeef",
        request_config={}, backend="pi", auth_mode="api_key", track="paper",
    )


@pytest.fixture
def ledger(tmp_path_factory):
    return R.SpendLedger(tmp_path_factory.mktemp("state") / "spend.csv")


def _rows(ledger, account):
    if not ledger.path.exists():
        return []
    with ledger.path.open(newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["account"] == account]


def _run(tmp_path, cells, cfg, ledger, chat=None, essay=None):
    return R.run_matrix(
        R.Matrix(cells=cells), runs_root=tmp_path, cfg=cfg,
        registry=load_model_registry(),
        chat_runner=chat or (lambda **k: None), code_runner=lambda **k: None,
        essay_runner=essay or (lambda **k: None),
        preflight_checks=False, spend_ledger=ledger,
    )


def _cfg(**caps):
    return load_run_config().model_copy(update={"spend_caps": caps})


def test_a_gemini_matrix_refuses_to_start_without_a_cap_for_the_project(tmp_path, ledger):
    with pytest.raises(R.SpendCapRequired, match=GCP):
        _run(tmp_path, [R.Cell("chat", "gemini-4-neon", "t01", 1)],
             _cfg(**{BEDROCK: 1000.0}), ledger)


def test_a_gemini_chat_cell_still_needs_the_bedrock_cap_for_its_simulator(tmp_path, ledger):
    with pytest.raises(R.SpendCapRequired, match=BEDROCK):
        _run(tmp_path, [R.Cell("chat", "gemini-4-neon", "t01", 1)],
             _cfg(**{GCP: 500.0}), ledger)


def test_a_gemini_essay_needs_only_the_project_cap(tmp_path, ledger):
    """No simulator in the essay setting, so nothing bills Bedrock."""
    cell = R.Cell("essay", "gemini-4-argon", "e01", 1)
    result = _run(tmp_path, [cell], _cfg(**{GCP: 500.0}), ledger,
                  essay=lambda **k: _meta(cell, usd=0.02))
    assert set(result.spend) == {GCP}
    assert [r["usd_estimate"] for r in _rows(ledger, GCP)] == ["0.02"]
    assert _rows(ledger, BEDROCK) == []


def test_each_account_records_only_its_own_part_of_a_gemini_chat_cell(tmp_path, ledger):
    cell = R.Cell("chat", "gemini-4-carbon", "t01", 1)
    sim_usage = {"inputTokens": 10_000, "outputTokens": 1_000}
    sim_usd = pricing.usd("human-sim", sim_usage)
    total = 0.50 + sim_usd
    result = _run(tmp_path, [cell], _cfg(**{BEDROCK: 1000.0, GCP: 500.0}), ledger,
                  chat=lambda **k: _meta(cell, usd=total, sim_usage=sim_usage))
    gcp, bedrock = _rows(ledger, GCP), _rows(ledger, BEDROCK)
    assert [r["run_id"] for r in gcp] == [r["run_id"] for r in bedrock] == [cell.run_id]
    assert float(gcp[0]["usd_estimate"]) == pytest.approx(0.50, abs=1e-6)
    assert float(bedrock[0]["usd_estimate"]) == pytest.approx(sim_usd, abs=1e-6)
    assert result.usd_by_account[GCP] == pytest.approx(0.50, abs=1e-6)
    assert result.usd_by_account[BEDROCK] == pytest.approx(sim_usd, abs=1e-6)


def test_a_bedrock_cell_books_its_whole_cost_to_bedrock(tmp_path, ledger):
    cell = R.Cell("chat", "opus-5", "t01", 1)
    sim_usage = {"inputTokens": 10_000, "outputTokens": 1_000}
    _run(tmp_path, [cell], _cfg(**{BEDROCK: 1000.0}), ledger,
         chat=lambda **k: _meta(cell, usd=1.25, sim_usage=sim_usage))
    assert [float(r["usd_estimate"]) for r in _rows(ledger, BEDROCK)] == [1.25]
    assert _rows(ledger, GCP) == []


def test_what_the_project_has_already_been_billed_counts_against_its_cap(tmp_path, ledger):
    ledger.append("probe-gemini-4-argon", "gemini-4-argon", GCP, "complete", 499.99,
                  runs_root=None)
    cell = R.Cell("essay", "gemini-4-argon", "e01", 1)
    with pytest.raises(R.SpendCapRequired, match="has already been billed"):
        _run(tmp_path, [cell], _cfg(**{GCP: 500.0}), ledger,
             essay=lambda **k: pytest.fail("must not launch past the cap"))


def test_preflight_refuses_when_google_credentials_cannot_be_loaded(monkeypatch):
    monkeypatch.setattr(P, "assert_pi_pin", lambda providers: "0.84.4")
    monkeypatch.setattr(P, "gcp_credentials_problem",
                        lambda: "no Google application-default credentials")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
    with pytest.raises(P.MissingProviderKey, match="application-default"):
        R.preflight([R.Cell("essay", "gemini-4-neon", "e01", 1)], load_run_config(),
                    load_model_registry())


def test_preflight_refuses_when_the_project_variable_is_unset(monkeypatch):
    monkeypatch.setattr(P, "assert_pi_pin", lambda providers: "0.84.4")
    monkeypatch.setattr(P, "gcp_credentials_problem", lambda: None)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(P.MissingProviderKey, match="GOOGLE_CLOUD_PROJECT"):
        R.preflight([R.Cell("essay", "gemini-4-neon", "e01", 1)], load_run_config(),
                    load_model_registry())


# ---------------------------------------------------------------- Gemini 4 thinking levels

ARGON_SENT = {"includeThoughts": True, "thinkingLevel": "MEDIUM"}


def _argon_route(upstream=None) -> Route:
    return Route(name="vertex-google",
                 upstream=f"http://127.0.0.1:{upstream.port}" if upstream else "https://x",
                 key=None, auth_style="gcp-adc", token_source=lambda: FAKE_ACCESS_TOKEN,
                 gcp_project=PROJECT, gcp_location="global",
                 thinking_overrides={"gemini-4-argon": ARGON_SENT})


def _body(thinking) -> bytes:
    gen = {"maxOutputTokens": 32000}
    if thinking is not None:
        gen["thinkingConfig"] = thinking
    return json.dumps({"contents": [], "generationConfig": gen}).encode()


def test_argons_budget_is_replaced_by_the_default_level():
    pi_sent = {"includeThoughts": True, "thinkingBudget": -1}
    body, change = _argon_route().rewrite_request(
        "publishers/google/models/gemini-4-argon:streamGenerateContent?alt=sse", _body(pi_sent))
    assert json.loads(body)["generationConfig"]["thinkingConfig"] == ARGON_SENT
    assert json.loads(body)["generationConfig"]["maxOutputTokens"] == 32000
    assert change["original"] == pi_sent and change["sent"] == ARGON_SENT


@pytest.mark.parametrize("rest, thinking", [
    # another model on the same route
    ("publishers/google/models/gemini-4-neon:streamGenerateContent",
     {"includeThoughts": True, "thinkingLevel": "MEDIUM"}),
    # Argon with no thinking config at all: nothing to replace
    ("publishers/google/models/gemini-4-argon:streamGenerateContent", None),
    # a free countTokens call
    ("publishers/google/models/gemini-4-argon:countTokens", None),
])
def test_everything_else_passes_through_byte_for_byte(rest, thinking):
    raw = _body(thinking)
    body, change = _argon_route().rewrite_request(rest, raw)
    assert body is raw and change is None


def test_upstream_gets_the_level_and_the_log_keeps_both(upstream, tmp_path):
    p = KeyProxy(routes={"vertex-google": _argon_route(upstream)}, run_token=RUN_TOKEN,
                 log_path=tmp_path / "api_traffic.jsonl")
    p.start()
    try:
        resp = httpx.post(
            f"{p.base_url}/vertex-google/publishers/google/models/gemini-4-argon:"
            f"generateContent",
            content=_body({"includeThoughts": True, "thinkingBudget": -1}),
            headers={"x-goog-api-key": RUN_TOKEN, "content-type": "application/json"},
            timeout=10)
        logged = _log(p)
    finally:
        p.stop()
    assert resp.status_code == 200
    sent = json.loads(upstream.requests[-1]["body"])
    assert sent["generationConfig"]["thinkingConfig"] == ARGON_SENT
    record = json.loads(logged.splitlines()[-1])
    assert record["request_body"]["generationConfig"]["thinkingConfig"]["thinkingBudget"] == -1
    assert record["request_rewrite"]["sent"] == ARGON_SENT


def test_every_gemini_4_row_overrides_pis_thinking_budget_with_googles_default_level():
    """Pi 0.84.4 sends thinkingBudget -1 for gemini-4-* ids, which Vertex rejects; each
    row names Google's documented default level instead."""
    registry = load_model_registry()
    expected = {"gemini-4-argon": "MEDIUM", "gemini-4-carbon": "MEDIUM",
                "gemini-4-hydrogen": "HIGH", "gemini-4-neon": "HIGH"}
    for key, level in expected.items():
        assert registry[key].google_thinking_config == {
            "includeThoughts": True, "thinkingLevel": level}, key
    assert all(registry[k].google_thinking_config is None
               for k in registry.models if k not in expected)
