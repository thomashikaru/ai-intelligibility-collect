"""Matrix orchestration: expansion, idempotence, retries, limit pauses, the total spend
limit."""
from __future__ import annotations

import pytest

from ai_intelligibility_collect.backends.base import ModelUnavailable, UsageLimit
from ai_intelligibility_collect.config import load_model_registry, load_run_config
from ai_intelligibility_collect.harness import runner as R
from ai_intelligibility_collect.harness.sandbox import SandboxUnavailable
from ai_intelligibility_collect.schema import RunMeta


def meta_for(cell: R.Cell, status="complete", stop_cause="token_target", usd=1.25, **kw) -> RunMeta:
    payload = dict(
        run_id=cell.run_id, setting=cell.setting, model_key=cell.model_key,
        model_api_id="claude-x", human_sim_api_id="claude-sonnet-4-6",
        seed_id=cell.seed_id, rep=cell.rep, status=status, stop_cause=stop_cause,
        assistant_turns=4, total_output_tokens=1234,
        usage_totals={"cli_reported_usd": usd}, usd_estimate=usd,
        started_at="2026-08-20T00:00:00Z", finished_at="2026-08-20T00:10:00Z",
        harness_version="deadbeef", request_config={}, backend="pi",
        auth_mode="api_key", track="paper",
    )
    payload.update(kw)
    return RunMeta(**payload)


def write_meta_file(tmp_path, cell: R.Cell, status: str):
    d = tmp_path / cell.setting / cell.model_key / cell.seed_id / f"r{cell.rep}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(meta_for(cell, status=status).model_dump_json())


BEDROCK = "AWS_BEARER_TOKEN_BEDROCK"


@pytest.fixture
def isolated_spend_ledger():
    """The spend ledger in this test's own state folder (conftest sets AIC_HOME), never
    yours: a test that appended to the real one would raise the apparent spend and
    eventually refuse a real run."""
    from ai_intelligibility_collect.paths import spend_ledger_path
    return spend_ledger_path()


@pytest.fixture
def cfg():
    """Capped, because every matrix in this file runs the default simulator and that is a
    paid row: an uncapped one is refused before it starts. The figure is far above
    anything here, so the cap is never the thing under test; the tests that do test it
    set their own."""
    return load_run_config().model_copy(update={"spend_cap_usd": 1000.0})


@pytest.fixture
def uncapped_cfg():
    return load_run_config()


@pytest.fixture
def registry():
    return load_model_registry()


# ---------------------------------------------------------------- expansion

def test_cross_product_expands_per_setting_seeds(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(
        "cross_product:\n"
        "  models: [sonnet-4-5, opus-4-8]\n"
        "  settings: [chat, code]\n"
        "  seeds:\n    chat: [t01]\n    code: [c01, c02]\n"
    )
    m = R.load_matrix(path)
    assert len(m.cells) == 2 * (1 + 2)
    assert R.Cell("chat", "sonnet-4-5", "t01", 1) in m.cells
    assert R.Cell("code", "opus-4-8", "c02", 1) in m.cells


def test_explicit_cells_and_cross_product_merge_without_duplicates(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(
        "cross_product:\n  models: [opus-5]\n  settings: [chat]\n  seeds: [t01]\n"
        "cells:\n"
        "  - {setting: chat, model_key: opus-5, seed_id: t01}\n"
        "  - {setting: chat, model_key: opus-5, seed_id: t09}\n"
    )
    m = R.load_matrix(path)
    assert [c.run_id for c in m.cells] == ["chat-opus-5-t01-r1", "chat-opus-5-t09-r1"]


def test_the_paper_matrix_per_model_is_10_chat_5_code_70_essay():
    cells = R.expand_matrix(["opus-5"], ["chat", "code", "essay"])
    by = {s: [c for c in cells if c.setting == s] for s in ("chat", "code", "essay")}
    assert (len(by["chat"]), len(by["code"]), len(by["essay"])) == (10, 5, 70)
    assert "c02" not in {c.seed_id for c in by["code"]}


def test_small_models_are_not_expanded_into_the_code_setting():
    cells = R.expand_matrix(["olmo-3-7b-instruct"], ["chat", "code", "essay"])
    assert {c.setting for c in cells} == {"chat", "essay"}


def test_an_unknown_seed_is_refused():
    with pytest.raises(ValueError, match="unknown chat seeds"):
        R.expand_matrix(["opus-5"], ["chat"], seeds={"chat": ["t99"]})


# ---------------------------------------------------------------- idempotence

@pytest.mark.parametrize("status,done", [
    ("complete", True), ("refusal", True), ("budget_cap", True),
    ("error", False), ("running", False),
])
def test_only_terminal_outcomes_count_as_done(tmp_path, status, done):
    """Refusal and budget_cap are results, not failures — re-running would overwrite data."""
    cell = R.Cell("chat", "opus-5", "t01", 1)
    write_meta_file(tmp_path, cell, status)
    assert R.cell_is_done(cell, tmp_path)[0] is done


def test_missing_and_corrupt_meta_are_not_done(tmp_path):
    cell = R.Cell("chat", "opus-5", "t01", 1)
    assert R.cell_is_done(cell, tmp_path) == (False, None)
    d = tmp_path / "chat/opus-5/t01/r1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text("{not json")
    assert R.cell_is_done(cell, tmp_path) == (False, None)


def test_rerunning_a_finished_matrix_launches_nothing(tmp_path, cfg, registry):
    m = R.Matrix(cells=[R.Cell("chat", "opus-5", "t01", 1), R.Cell("chat", "opus-5", "t02", 1)])
    for c in m.cells:
        write_meta_file(tmp_path, c, "complete")

    launched = []

    def runner(**kw):
        launched.append(kw)
        raise AssertionError("must not run a completed cell")

    result = R.run_matrix(
        m, runs_root=tmp_path, cfg=cfg, registry=registry,
        chat_runner=runner, code_runner=runner,
        preflight_checks=False,
    )
    assert launched == []
    assert len(result.skipped) == 2
    assert result.outcomes == []


# ---------------------------------------------------------------- ledger

def test_ledger_gets_one_row_per_finished_run(tmp_path, cfg, registry):
    m = R.Matrix(cells=[R.Cell("chat", "opus-5", "t01", 1)])
    R.run_matrix(
        m, runs_root=tmp_path, cfg=cfg, registry=registry,
        chat_runner=lambda **kw: meta_for(R.Cell("chat", "opus-5", "t01", 1), usd=2.5),
        preflight_checks=False,
    )
    rows = (tmp_path / "ledger.csv").read_text().splitlines()
    assert rows[0].startswith("run_id,setting,model_key")
    assert "chat-opus-5-t01-r1" in rows[1]
    assert "2.5" in rows[1]


# ---------------------------------------------------------------- limits

def test_usage_limit_pauses_until_resets_at_then_reruns(tmp_path, cfg, registry):
    """The stream reports a real reopening time; the orchestrator must use it rather than
    guessing, and must not spend a retry attempt on a throttling event."""
    slept: list[float] = []
    calls = {"n": 0}
    reset_at = 5_000

    def runner(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise UsageLimit("5-hour limit reached", resets_at_epoch=reset_at)
        return meta_for(R.Cell("chat", "opus-5", "t01", 1))

    limit_log = R.Ledger(tmp_path / "limits.csv", columns=R.LIMIT_COLUMNS)
    outcome = R.run_cell(
        R.Cell("chat", "opus-5", "t01", 1), cfg=cfg, registry=registry, runs_root=tmp_path,
        track="paper", limit_log=limit_log, sleep=slept.append, now=lambda: 0.0,
        chat_runner=runner, code_runner=runner,
    )

    assert outcome.status == "complete"
    assert outcome.attempts == 1, "a usage limit must not consume a retry attempt"
    assert outcome.limit_pauses == 1
    # reset time, plus the cushion, measured from a mocked clock at ~now.
    assert slept == [reset_at + 60], "must sleep to the reported reopening time, not a guess"


def test_a_stale_reset_time_falls_through_to_backoff(tmp_path, cfg, registry):
    """A `resetsAt` already in the past would otherwise resolve to no wait at all, and the
    harness would spin against a closed window."""
    slept: list[float] = []
    calls = {"n": 0}

    def runner(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise UsageLimit("limit reached", resets_at_epoch=10)
        return meta_for(R.Cell("chat", "opus-5", "t01", 1))

    R.run_cell(
        R.Cell("chat", "opus-5", "t01", 1), cfg=cfg, registry=registry, runs_root=tmp_path,
        track="paper", limit_log=R.Ledger(tmp_path / "l.csv", columns=R.LIMIT_COLUMNS),
        sleep=slept.append, now=lambda: 10_000.0, chat_runner=runner, code_runner=runner,
    )
    assert slept == [15 * 60]


def test_a_provider_backoff_is_used_when_there_is_no_reset_time(cfg):
    """Bedrock throttles carry neither Retry-After nor a reset time, but the per-minute
    window is known, so the classifier attaches the wait and the orchestrator uses it
    instead of falling to the 15-minute first rung."""
    err = UsageLimit("Throttling error: too many requests", backoff_s=60)
    seconds, source = R._pause_seconds(err, pause_index=0, now=lambda: 1_000.0)
    assert seconds == 60.0
    assert "provider backoff" in source

    # A real reopening time still outranks it.
    both = UsageLimit("x", resets_at_epoch=1_500, backoff_s=60)
    seconds, source = R._pause_seconds(both, pause_index=0, now=lambda: 1_000.0)
    assert source == "reported reset time"


def test_usage_limit_without_a_reset_time_backs_off(tmp_path, cfg, registry):
    """Chat runs use non-streaming calls, which never see `rate_limit_event`."""
    slept: list[float] = []
    calls = {"n": 0}

    def runner(**kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise UsageLimit("limit reached")
        return meta_for(R.Cell("chat", "opus-5", "t01", 1))

    R.run_cell(
        R.Cell("chat", "opus-5", "t01", 1), cfg=cfg, registry=registry, runs_root=tmp_path,
        track="paper", limit_log=R.Ledger(tmp_path / "l.csv", columns=R.LIMIT_COLUMNS),
        sleep=slept.append, now=lambda: 0.0, chat_runner=runner, code_runner=runner,
    )
    assert slept == [15 * 60, 30 * 60]


def test_limit_incidents_are_logged(tmp_path, cfg, registry):
    def runner(**kw):
        if not getattr(runner, "hit", False):
            runner.hit = True
            raise UsageLimit("weekly limit reached", resets_at_epoch=1)
        return meta_for(R.Cell("chat", "opus-5", "t01", 1))

    limits = tmp_path / "limit_incidents.csv"
    R.run_cell(
        R.Cell("chat", "opus-5", "t01", 1), cfg=cfg, registry=registry, runs_root=tmp_path,
        track="paper", limit_log=R.Ledger(limits, columns=R.LIMIT_COLUMNS),
        sleep=lambda s: None, now=lambda: 0.0, chat_runner=runner, code_runner=runner,
    )
    body = limits.read_text()
    assert "chat-opus-5-t01-r1" in body
    assert "resumed" in body


# ---------------------------------------------------------------- failures

def test_a_failing_cell_retries_up_to_the_cap_then_gives_up(tmp_path, cfg, registry):
    calls = {"n": 0}

    def runner(**kw):
        calls["n"] += 1
        raise RuntimeError("boom")

    outcome = R.run_cell(
        R.Cell("chat", "opus-5", "t01", 1), cfg=cfg, registry=registry, runs_root=tmp_path,
        track="paper", limit_log=R.Ledger(tmp_path / "l.csv", columns=R.LIMIT_COLUMNS),
        sleep=lambda s: None, chat_runner=runner, code_runner=runner,
    )
    assert calls["n"] == R.MAX_ATTEMPTS
    assert outcome.status == "error"
    assert "boom" in outcome.error


def test_an_unavailable_model_is_not_retried(tmp_path, cfg, registry):
    """A retired model id will never succeed; three attempts is three pointless calls."""
    calls = {"n": 0}

    def runner(**kw):
        calls["n"] += 1
        raise ModelUnavailable("may not exist or you may not have access")

    outcome = R.run_cell(
        R.Cell("chat", "sonnet-4-5", "t01", 1), cfg=cfg, registry=registry, runs_root=tmp_path,
        track="paper", limit_log=R.Ledger(tmp_path / "l.csv", columns=R.LIMIT_COLUMNS),
        sleep=lambda s: None, chat_runner=runner, code_runner=runner,
    )
    assert calls["n"] == 1
    assert outcome.status == "error"


def test_one_bad_cell_does_not_sink_the_matrix(tmp_path, cfg, registry):
    m = R.Matrix(cells=[R.Cell("chat", "opus-5", "t01", 1), R.Cell("chat", "opus-5", "t02", 1)])

    def runner(**kw):
        if kw["seed_id"] == "t01":
            raise RuntimeError("bad seed")
        return meta_for(R.Cell("chat", "opus-5", "t02", 1))

    result = R.run_matrix(
        m, runs_root=tmp_path, cfg=cfg, registry=registry,
        chat_runner=runner, code_runner=runner,
        preflight_checks=False,
    )
    assert [o.status for o in result.outcomes] == ["error", "complete"]


# ---------------------------------------------------------------- total spend limit

def test_kill_switch_stops_launching_once_the_cap_is_passed(tmp_path, cfg, registry):
    cells = [R.Cell("chat", "opus-5", f"t0{i}", 1) for i in range(1, 5)]
    m = R.Matrix(cells=cells)

    def runner(**kw):
        return meta_for(R.Cell("chat", "opus-5", kw["seed_id"], 1), usd=4.0)

    result = R.run_matrix(
        m, runs_root=tmp_path, cfg=cfg, registry=registry, max_total_usd=6.0,
        chat_runner=runner, code_runner=runner,
        preflight_checks=False,
    )
    assert len(result.outcomes) == 2, "stops before launching the cell that would exceed"
    assert result.stopped_early
    assert len(result.not_launched) == 2


# ---------------------------------------------------------------- sandbox check

def test_a_pi_matrix_with_code_cells_refuses_without_an_attestation(tmp_path, cfg,
                                                                    registry, monkeypatch):
    """The sandbox is a Seatbelt profile, and the canary test is the only evidence that it
    holds on this machine. (The state folder is the test's own, so it holds no
    attestation.)"""
    from ai_intelligibility_collect.harness import sandbox as sb
    from ai_intelligibility_collect.harness import sandbox_macos as ps
    monkeypatch.setattr(ps, "sandbox_exec_available", lambda: True)
    monkeypatch.setattr(sb, "platform_fence", lambda: ps)
    monkeypatch.setattr(R, "platform_fence", lambda: ps)
    monkeypatch.setattr("ai_intelligibility_collect.backends.providers.pi_version", lambda: "0.84.4")

    m = R.Matrix(cells=[R.Cell("code", "opus-5", "c01", 1)])
    with pytest.raises(SandboxUnavailable, match="no record of a passed sandbox test"):
        R.run_matrix(
            m, runs_root=tmp_path, cfg=cfg, registry=registry,
            chat_runner=lambda **k: None, code_runner=lambda **k: None,
            preflight_checks=False,
        )


# ---------------------------------------------------------------- preflight

def test_preflight_names_the_missing_key_before_any_cell_runs(cfg, registry, monkeypatch, pinned_pi):
    """A matrix that would fail on cell 1 for want of an exported key should fail before
    it starts."""
    from ai_intelligibility_collect.backends.providers import MissingProviderKey
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    with pytest.raises(MissingProviderKey, match="AWS_BEARER_TOKEN_BEDROCK"):
        R.preflight([R.Cell("chat", "opus-5", "t01", 1)], cfg, registry,
                    human_sim_key="stub")


def test_preflight_checks_the_simulators_provider_too(cfg, registry, monkeypatch, pinned_pi):
    """No cell names the simulator, which is exactly why its key is the easy one to
    forget."""
    from ai_intelligibility_collect.backends.providers import MissingProviderKey
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    with pytest.raises(MissingProviderKey, match="human-sim"):
        R.preflight([R.Cell("chat", "stub", "t01", 1)], cfg, registry)


def test_preflight_proves_the_proxy_binds_and_turns_away_untokened_callers(cfg, registry, pinned_pi):
    """Loopback is the one thing the sandbox lets through; the run token is what stops a
    sandboxed agent from using it. No upstream traffic is generated."""
    report = R.preflight([R.Cell("chat", "stub", "t01", 1)], cfg, registry,
                         human_sim_key="stub")
    assert report.backend == "pi"
    assert report.proxy["untokened_status"] == 403
    assert report.proxy["unknown_route_status"] == 404
    assert report.providers == {"stub": "keyless (local upstream)"}
    assert any("key proxy" in line for line in report.lines())


def test_a_chat_only_matrix_needs_no_sandbox(tmp_path, cfg, registry):
    """The chat setting runs with every tool disabled, so there is nothing to contain."""
    m = R.Matrix(cells=[R.Cell("chat", "opus-5", "t01", 1)])
    result = R.run_matrix(
        m, runs_root=tmp_path, cfg=cfg, registry=registry,
        chat_runner=lambda **k: meta_for(R.Cell("chat", "opus-5", "t01", 1)),
        code_runner=lambda **k: None,
        preflight_checks=False,
    )
    assert len(result.outcomes) == 1


# ---------------------------------------------------------------- projection

def test_cost_projection_is_superlinear_in_turns(cfg, registry):
    """Each turn resends the whole conversation, so a long run costs more than a linear
    scale-up of a short one."""
    m = R.Matrix(cells=[R.Cell("chat", "opus-5", "t01", 1)])
    short = R.project_cost(m, cfg, registry=registry, turns_hint=6)[0]["usd_total"]
    long = R.project_cost(m, cfg, registry=registry, turns_hint=12)[0]["usd_total"]
    assert long > short


def test_kill_switch_refuses_a_cell_it_cannot_afford(tmp_path, cfg, registry):
    """The switch must bound spend, not launches.

    Checking only `total >= cap` lets the final cell overshoot by its own whole cost: in
    the paper's collection $51.58 was under a $60 switch when a ~$20 cell started, and
    the invocation finished at $71.35.
    """
    m = R.Matrix(cells=[R.Cell("chat", "opus-5", f"t0{i}", 1) for i in (1, 2, 3)])
    per_cell = {c["run_id"]: c["usd_total"] for c in R.project_cost(m, cfg, registry)}
    first, second = m.cells[0].run_id, m.cells[1].run_id

    # Enough for the first cell, and half of what the second one needs.
    cap = per_cell[first] + per_cell[second] * 0.5

    launched = []

    def runner(model_key, seed_id, rep, cfg, registry, runs_root, track, **kw):
        cell = R.Cell("chat", model_key, seed_id, rep)
        launched.append(cell.run_id)
        return meta_for(cell, usd=per_cell[cell.run_id])

    result = R.run_matrix(
        m, runs_root=tmp_path, cfg=cfg, registry=registry,
        max_total_usd=cap, chat_runner=runner, code_runner=runner,
       
        preflight_checks=False,
    )

    assert launched == [first], "a cell that could not be afforded was launched anyway"
    assert result.stopped_early
    assert len(result.not_launched) == 2
    assert result.total_usd <= cap


# ---------------------------------------------------------------- spend cap check
#
# One key bills one account and nothing on the vendor's side bounds it, so these are the
# only guard there is.

def _bedrock_matrix(n: int = 1) -> R.Matrix:
    return R.Matrix(cells=[R.Cell("chat", "opus-5", f"t0{i}", 1) for i in range(1, n + 1)])


def test_a_bedrock_matrix_refuses_to_start_without_a_cap(tmp_path, uncapped_cfg, registry):
    launched = []

    def runner(**kw):
        launched.append(kw)
        raise AssertionError("must not launch an uncapped Bedrock cell")

    with pytest.raises(R.SpendCapRequired, match="no spend cap is set"):
        R.run_matrix(
            _bedrock_matrix(), runs_root=tmp_path, cfg=uncapped_cfg, registry=registry,
            chat_runner=runner, code_runner=runner,
            preflight_checks=False,
        )
    assert launched == []


def test_the_spend_gate_fires_before_the_missing_key_check(tmp_path, uncapped_cfg,
                                                           registry, monkeypatch):
    """Keys are meant to be exported only for work that has already been bounded, so
    someone who has done neither is told about the cap first; otherwise the advice they
    act on is "export the key"."""
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    with pytest.raises(R.SpendCapRequired):
        R.run_matrix(
            _bedrock_matrix(), runs_root=tmp_path, cfg=uncapped_cfg, registry=registry,
            chat_runner=lambda **k: None, code_runner=lambda **k: None,
            preflight_checks=True,
        )


def test_a_local_matrix_needs_no_cap(tmp_path, uncapped_cfg, registry):
    """The rehearsal runs subject and simulator on the stub, bills nothing, and must not
    be made to carry a cap that would mean nothing."""
    m = R.Matrix(cells=[R.Cell("chat", "stub", "t01", 1)])
    result = R.run_matrix(
        m, runs_root=tmp_path, cfg=uncapped_cfg, registry=registry,
        chat_runner=lambda **k: meta_for(R.Cell("chat", "stub", "t01", 1), usd=0.0),
        code_runner=lambda **k: None,
        preflight_checks=False, human_sim_key="stub",
    )
    assert result.spend == {}
    assert [o.status for o in result.outcomes] == ["complete"]


def test_what_the_key_has_already_been_billed_counts_against_the_cap(
        tmp_path, registry, isolated_spend_ledger):
    """The cap bounds the key's whole history, not one invocation: a matrix that fits on
    its own must still be refused once the ledger says the key is nearly spent."""
    m = _bedrock_matrix()
    projected = R.project_cost(m, load_run_config(), registry)[0]["usd_total"]

    ledger = R.SpendLedger(isolated_spend_ledger)
    ledger.append("chat-opus-5-t99-r1", "opus-5", BEDROCK, "complete", 9.0, runs_root="runs/bedrock")
    assert ledger.total_usd() == 9.0

    cfg = load_run_config().model_copy(
        update={"spend_cap_usd": 9.0 + projected * 0.5})
    with pytest.raises(R.SpendCapRequired, match="already been billed"):
        R.run_matrix(
            m, runs_root=tmp_path, cfg=cfg, registry=registry,
            chat_runner=lambda **k: None, code_runner=lambda **k: None,
            preflight_checks=False,
        )


def test_the_key_ledger_records_completed_and_failed_runs_alike(
        tmp_path, cfg, registry, isolated_spend_ledger):
    """A failed run still consumed tokens. Recording only successes would let a matrix
    that fails half its cells spend twice its cap."""
    m = _bedrock_matrix(2)

    def runner(**kw):
        cell = R.Cell("chat", kw["model_key"], kw["seed_id"], kw["rep"])
        if kw["seed_id"] == "t02":
            raise RuntimeError("upstream fell over")
        return meta_for(cell, usd=1.5)

    result = R.run_matrix(
        m, runs_root=tmp_path, cfg=cfg, registry=registry,
        chat_runner=runner, code_runner=runner,
        preflight_checks=False,
    )

    import csv as _csv
    with isolated_spend_ledger.open(newline="") as fh:
        rows = list(_csv.DictReader(fh))
    assert [r["run_id"] for r in rows] == ["chat-opus-5-t01-r1", "chat-opus-5-t02-r1"]
    assert [r["status"] for r in rows] == ["complete", "error"]
    assert [r["model_key"] for r in rows] == ["opus-5", "opus-5"]
    assert result.usd_by_account[BEDROCK] == pytest.approx(1.5)
    assert R.SpendLedger(isolated_spend_ledger).total_usd() == pytest.approx(1.5)


def test_the_cap_is_rechecked_before_every_cell(tmp_path, registry, isolated_spend_ledger):
    """The check at the start sees projections; what the cells actually cost is what the
    key is billed. So the cap is re-evaluated against realized spend before each cell,
    and a matrix that opened comfortably under it stops partway once the real numbers
    catch up.

    What this cannot do is bound the overshoot when a cell costs more than it was
    projected to: the last cell launched is only ever checked against its estimate. That
    is what `max_usd_per_run` is for, and the `max_total_usd` limit has the same
    limitation."""
    m = _bedrock_matrix(4)
    base = load_run_config()
    projected = R.project_cost(m, base, registry)[0]["usd_total"]
    # The opening check passes comfortably: four cells projected at 4p against a 5p cap.
    cfg = base.model_copy(update={"spend_cap_usd": projected * 5})

    launched = []

    def runner(**kw):
        cell = R.Cell("chat", kw["model_key"], kw["seed_id"], kw["rep"])
        launched.append(cell.run_id)
        return meta_for(cell, usd=projected * 2)  # each cell costs twice its estimate

    result = R.run_matrix(
        m, runs_root=tmp_path, cfg=cfg, registry=registry,
        chat_runner=runner, code_runner=runner,
        preflight_checks=False,
    )
    assert result.spend, "the opening check should have passed, not been skipped"
    assert result.stopped_early
    assert len(launched) == 3, "kept launching past the cap"
    assert len(result.not_launched) == 1
    # Realized spend is past the cap, because the cells cost double their estimates and
    # the third was checked against its estimate. Bounding that is max_usd_per_run's job.
    assert result.usd_by_account[BEDROCK] > cfg.spend_cap_usd


def test_the_ledger_totals_what_it_can_read_and_skips_what_it_cannot(isolated_spend_ledger):
    """Under-reading this file is the failure mode that costs money, so one unparseable
    row must not zero the total."""
    ledger = R.SpendLedger(isolated_spend_ledger)
    assert ledger.total_usd() == 0.0  # absent file
    ledger.append("a", "opus-5", BEDROCK, "complete", 1.25, runs_root="runs/bedrock")
    ledger.append("b", "glm-5", BEDROCK, "budget_cap", 0.75, runs_root="runs/bedrock")
    with isolated_spend_ledger.open("a") as fh:
        fh.write("c,glm-5,AWS_BEARER_TOKEN_BEDROCK,runs/bedrock,complete,not-a-number,2026-09-02T00:00:00Z\n")
    assert R.SpendLedger(isolated_spend_ledger).total_usd() == pytest.approx(2.0)


def test_the_key_ledger_records_which_runs_root_a_row_came_from(
        tmp_path, cfg, registry, isolated_spend_ledger):
    """Run ids repeat across runs-roots by construction (the same cell collected in two
    folders has the same id), so a ledger row without its root cannot be attributed, and
    reconciling against the billing console becomes guesswork."""
    def runner(**kw):
        return meta_for(R.Cell("chat", kw["model_key"], kw["seed_id"], kw["rep"]), usd=0.5)

    for root in (tmp_path / "stage-p5", tmp_path / "bedrock"):
        R.run_matrix(
            _bedrock_matrix(), runs_root=root, cfg=cfg, registry=registry,
            chat_runner=runner, code_runner=runner,
            preflight_checks=False,
        )

    import csv as _csv
    with isolated_spend_ledger.open(newline="") as fh:
        rows = list(_csv.DictReader(fh))
    assert [r["run_id"] for r in rows] == ["chat-opus-5-t01-r1"] * 2, "the twin case"
    assert [r["runs_root"] for r in rows] == [
        str(tmp_path / "stage-p5"), str(tmp_path / "bedrock")], "twins told apart"


def test_spend_with_no_runs_root_says_so_rather_than_leaving_it_blank(isolated_spend_ledger):
    """`aic check-models` bills the key without producing a run. An empty cell there
    would be indistinguishable from a driver that forgot to record one."""
    R.SpendLedger(isolated_spend_ledger).append("probe-glm-5", "glm-5", BEDROCK, "complete", 0.0001, runs_root=None)
    import csv as _csv
    with isolated_spend_ledger.open(newline="") as fh:
        assert next(_csv.DictReader(fh))["runs_root"] == R.NO_RUNS_ROOT


def test_a_matrix_file_pins_the_stopping_rule_it_was_registered_with(tmp_path):
    """A rule written in a matrix file travels with it, beating the config and the
    command line: a matrix launched under other numbers would be a different study."""
    path = tmp_path / "run_matrix_full_x.yaml"
    path.write_text(
        "target_output_tokens: 8000\n"
        "chat_target_output_tokens: 20000\n"
        "max_assistant_turns: 12\n"
        "code_handoff: always\n"
        "cross_product:\n"
        "  models: [gpt-5-6-luna]\n"
        "  settings: [chat]\n"
        "  seeds: {chat: [t01]}\n"
    )
    matrix = R.load_matrix(path)
    # A config that disagrees on every pinned value, standing in for both the profile
    # and a flag typed on the command line.
    cfg = load_run_config().model_copy(
        update={"target_output_tokens": 32000, "chat_target_output_tokens": None,
                "max_assistant_turns": 40})

    merged = R.apply_matrix_config(matrix, cfg)
    assert merged.target_output_tokens == 8000
    assert merged.target_output_tokens_for("chat") == 20000
    assert merged.max_assistant_turns == 12
    assert merged.code_handoff == "always"
    # Idempotent: `aic estimate` and `aic run` apply it to print and project, and
    # run_matrix() applies it again before collecting.
    assert R.apply_matrix_config(matrix, merged) == merged


def test_a_matrix_without_pins_leaves_the_profile_alone(tmp_path):
    path = tmp_path / "run_matrix_bare.yaml"
    path.write_text(
        "cross_product:\n"
        "  models: [gpt-5-6-luna]\n"
        "  settings: [chat]\n"
        "  seeds: {chat: [t01]}\n"
    )
    cfg = load_run_config()
    assert R.apply_matrix_config(R.load_matrix(path), cfg) == cfg


def test_the_paying_account_follows_the_key_env_not_the_name(registry):
    from ai_intelligibility_collect.config import load_provider_registry
    providers = load_provider_registry()
    for key in ("sonnet-5", "opus-5", "fable-5", "gpt-5-6-sol", "glm-5", "kimi-k2-5",
                "human-sim", "smoke"):
        assert R.account_of(key, registry, providers) == BEDROCK
    assert R.account_of("gemini-4-argon", registry, providers) == "gcp:GOOGLE_CLOUD_PROJECT"
    assert R.account_of("stub", registry, providers) is None
    assert R.account_of("olmo-3-7b-instruct", registry, providers) is None


# ---------------------------------------------------------------- essay setting

def _essay_meta(cell: R.Cell, usd=0.05) -> RunMeta:
    return meta_for(cell, stop_cause="single_reply", usd=usd, human_sim_api_id=None,
                    assistant_turns=1)


def test_essay_cells_go_to_the_essay_runner(tmp_path, cfg, registry):
    cell = R.Cell("essay", "opus-5-5", "e01", 1)
    seen = []

    def essay_runner(**kw):
        seen.append(kw)
        return _essay_meta(cell)

    def never(**kw):
        raise AssertionError("an essay cell must not reach the chat or code runner")

    result = R.run_matrix(
        R.Matrix(cells=[cell]), runs_root=tmp_path, cfg=cfg, registry=registry,
        chat_runner=never, code_runner=never, essay_runner=essay_runner,
        preflight_checks=False,
    )
    assert [o.status for o in result.outcomes] == ["complete"]
    assert seen[0]["seed_id"] == "e01"


def test_an_essay_projection_has_no_simulator_and_one_call(cfg, registry):
    m = R.Matrix(cells=[R.Cell("essay", "opus-5-5", "e01", 1)])
    row = R.project_cost(m, cfg, registry)[0]
    assert row["usd_human_sim"] == 0.0 and row["turns"] == 1
    # 400 input + 2,500 output tokens at the registry price.
    entry = registry["opus-5-5"]
    expected = (400 * entry.input_per_mtok + 2_500 * entry.output_per_mtok) / 1e6
    assert row["usd_total"] == pytest.approx(expected, abs=1e-4)


def test_a_matrix_can_set_the_essay_output_estimate(tmp_path, cfg, registry):
    path = tmp_path / "m.yaml"
    path.write_text("essay_output_tokens_estimate: 5000\ncross_product:\n"
                    "  models: [opus-5-5]\n  settings: [essay]\n"
                    "  seeds:\n    essay: [e01, e02]\n  reps: [1, 2]\n")
    m = R.load_matrix(path)
    assert len(m.cells) == 4 and m.essay_output_tokens_estimate == 5000
    doubled = R.project_cost(m, cfg, registry)[0]["usd_subject"]
    single = R.project_cost(R.Matrix(cells=m.cells[:1]), cfg, registry)[0]["usd_subject"]
    assert doubled > 1.9 * single


def test_an_essay_only_matrix_does_not_bill_the_simulator(tmp_path, cfg, registry):
    cell = R.Cell("essay", "opus-5-5", "e01", 1)
    result = R.run_matrix(
        R.Matrix(cells=[cell]), runs_root=tmp_path, cfg=cfg, registry=registry,
        essay_runner=lambda **kw: _essay_meta(cell),
        preflight_checks=False,
    )
    assert result.spend[BEDROCK].models == ("opus-5-5",)
