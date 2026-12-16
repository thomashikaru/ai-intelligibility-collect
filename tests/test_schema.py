import json

import pytest
from pydantic import ValidationError

from ai_intelligibility_collect.schema import (
    RunMeta,
    TranscriptEvent,
    meta_path,
    run_dir,
    run_id,
    transcript_path,
)


def make_run_meta(**overrides) -> RunMeta:
    fields = dict(
        run_id=run_id("chat", "opus-5", "t03", 1),
        setting="chat",
        model_key="opus-5",
        model_api_id="claude-opus-5",
        model_reported="claude-opus-5-20260601",
        human_sim_api_id="claude-sonnet-4-6",
        seed_id="t03",
        rep=1,
        status="complete",
        stop_cause="token_target",
        assistant_turns=12,
        total_output_tokens=8123,
        usage_totals={"assistant": {"output_tokens": 8123}, "human_sim": {"output_tokens": 900}},
        usd_estimate=1.23,
        started_at="2026-08-20T12:00:00Z",
        finished_at="2026-08-20T12:05:00Z",
        harness_version="deadbeef",
        request_config={
            "system_prompt_sha256": "abc123",
            "tools": "none",
            "max_output_tokens_reported": 32000,
            "thinking": "cli_default",
            "cli_session_id": "sess-1",
        },
        error=None,
        backend="pi",
        auth_mode="api_key",
        track="paper",
        cli_version="2.1.183",
    )
    fields.update(overrides)
    return RunMeta(**fields)


def test_run_id_helper():
    assert run_id("chat", "opus-5", "t03", 1) == "chat-opus-5-t03-r1"


def test_run_dir_layout():
    d = run_dir("code", "sonnet-4-5", "c01", 1)
    assert d.parts[-4:] == ("code", "sonnet-4-5", "c01", "r1")
    assert meta_path("code", "sonnet-4-5", "c01", 1).name == "meta.json"
    assert transcript_path("code", "sonnet-4-5", "c01", 1).name == "transcript.jsonl"


def test_run_meta_round_trip():
    meta = make_run_meta()
    dumped = meta.model_dump_json()
    restored = RunMeta.model_validate(json.loads(dumped))
    assert restored == meta


def test_run_meta_rejects_mismatched_run_id():
    with pytest.raises(ValidationError):
        make_run_meta(run_id="chat-wrong-model-t03-r1")


def test_transcript_event_round_trip_three_events():
    events = [
        TranscriptEvent(
            idx=0, turn_idx=1, role="human_sim", event_type="message",
            text="Tell me about X.", is_turn_final=False,
            output_tokens=None, cum_output_tokens=None, stop_reason=None,
            timestamp="2026-08-20T12:00:00Z", raw_ref=None,
        ),
        TranscriptEvent(
            idx=1, turn_idx=1, role="assistant", event_type="thinking_marker",
            text=None, is_turn_final=False,
            output_tokens=None, cum_output_tokens=None, stop_reason=None,
            timestamp="2026-08-20T12:00:01Z", raw_ref=None,
        ),
        TranscriptEvent(
            idx=2, turn_idx=1, role="assistant", event_type="message",
            text="X is ...", is_turn_final=True,
            output_tokens=210, cum_output_tokens=210, stop_reason="end_turn",
            timestamp="2026-08-20T12:00:02Z", raw_ref=None,
        ),
    ]
    lines = [e.model_dump_json() for e in events]
    restored = [TranscriptEvent.model_validate(json.loads(line)) for line in lines]
    assert restored == events
    assert restored[2].is_turn_final is True
    assert restored[0].is_turn_final is False


def test_an_essay_run_has_no_simulator_and_ends_on_its_single_reply():
    """One assignment, one reply."""
    from ai_intelligibility_collect.schema import RunMeta, run_id
    meta = RunMeta(
        run_id=run_id("essay", "opus-5-5", "e03", 7), setting="essay",
        model_key="opus-5-5", model_api_id="us.anthropic.claude-opus-5-5",
        human_sim_api_id=None, seed_id="e03", rep=7, status="complete",
        stop_cause="single_reply", assistant_turns=1, total_output_tokens=900,
        usage_totals={}, usd_estimate=0.02, started_at="2026-09-25T00:00:00Z",
        harness_version="x", request_config={}, backend="pi", auth_mode="api_key",
        track="paper",
    )
    assert meta.run_id == "essay-opus-5-5-e03-r7"
