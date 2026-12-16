"""The essay run against a scripted backend session: one assignment in,
one reply out, no simulator, and the chat setting's recording conventions."""
from __future__ import annotations

import json

import pytest

from ai_intelligibility_collect.backends.base import (
    BackendError,
    Completion,
    ModelUnavailable,
    UsageLimit,
)
from ai_intelligibility_collect.config import RunConfig
from ai_intelligibility_collect.harness.essay import run_essay_session
from ai_intelligibility_collect.harness.prompts import essay_assistant_system_prompt, sha256_text
from ai_intelligibility_collect.schema import RunMeta, TranscriptEvent
from ai_intelligibility_collect.seeds import get_essay_seed

pytestmark = pytest.mark.usefixtures("fake_backend")


def cfg() -> RunConfig:
    return RunConfig(backend="pi", target_output_tokens=1000,
                     max_assistant_turns=10, human_sim_max_tokens=500,
                     assistant_max_tokens_chat=32000, max_usd_per_run=1.0, concurrency=1)


def completion(text="Dear Principal,\n\nPhones help.", output_tokens=900,
               stop_reason="end_turn", model_api_id="claude-haiku-4-5") -> Completion:
    return Completion(
        text=text, stop_reason=stop_reason,
        usage={"input_tokens": 150, "output_tokens": output_tokens,
               "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
               "thinking_tokens": 300},
        model_reported=model_api_id, cost_usd=0.004, session_id="sess",
        raw={"uuid": "u1", "duration_ms": 21000, "max_output_tokens_reported": 32000,
             "modelUsage": {model_api_id: {"inputTokens": 150,
                                           "outputTokens": output_tokens}}},
    )


class ScriptedSession:
    def __init__(self, script, record):
        self.script = list(script)
        self.session_id = "essay-session"
        self.record = record

    def send(self, user_text):
        self.record.setdefault("sent", []).append(user_text)
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def request_config(self):
        return {"tools": "none", "cli_session_id": self.session_id}


def run(tmp_path, script, seed_id="e05"):
    record: dict = {}

    def factory(**kwargs):
        record["factory_kwargs"] = kwargs
        return ScriptedSession(script, record)

    meta = run_essay_session(
        model_key="smoke", seed_id=seed_id, rep=3, cfg=cfg(),
        runs_root=tmp_path / "runs", session_factory=factory, sleep=lambda s: None,
    )
    rdir = tmp_path / "runs" / "essay" / "smoke" / seed_id / "r3"
    events = [TranscriptEvent(**json.loads(line))
              for line in (rdir / "transcript.jsonl").read_text().splitlines()]
    return meta, events, record, rdir


def test_one_assignment_one_reply(tmp_path):
    meta, events, record, _ = run(tmp_path, [completion()])
    assert meta.run_id == "essay-smoke-e05-r3"
    assert (meta.setting, meta.status, meta.stop_cause) == ("essay", "complete", "single_reply")
    assert meta.assistant_turns == 1
    assert meta.human_sim_api_id is None
    assert [(e.role, e.is_turn_final) for e in events] == [("human_sim", False),
                                                           ("assistant", True)]


def test_the_user_message_is_the_assignment_byte_for_byte(tmp_path):
    _, events, record, _ = run(tmp_path, [completion()])
    assignment = get_essay_seed("e05").assignment
    assert record["sent"] == [assignment]
    assert events[0].text == assignment
    assert assignment.endswith(" ")


def test_no_tools_and_the_identity_line_system_prompt(tmp_path):
    meta, _, record, _ = run(tmp_path, [completion()])
    assert record["factory_kwargs"]["tools"] == ""
    assert record["factory_kwargs"]["system_prompt"] == essay_assistant_system_prompt()
    rc = meta.request_config
    assert rc["system_prompt_sha256"] == sha256_text(essay_assistant_system_prompt())
    assert rc["tools"] == "none"
    assert rc["essay"]["assignment_sha256"] == get_essay_seed("e05").assignment_sha256
    assert "human_sim" not in rc


def test_tokens_and_cost_are_recorded(tmp_path):
    meta, events, _, rdir = run(tmp_path, [completion(output_tokens=1200)])
    reply = events[1]
    assert (reply.output_tokens, reply.thinking_tokens, reply.duration_ms) == (1200, 300, 21000)
    assert meta.total_output_tokens == 1200
    assert meta.usd_estimate > 0
    assert (rdir / "cli_results.jsonl").exists()
    RunMeta.model_validate_json((rdir / "meta.json").read_text())


def test_a_refusal_is_recorded_and_kept_out_of_the_corpus(tmp_path):
    meta, events, _, _ = run(tmp_path, [completion(text="I can't.", stop_reason="refusal")])
    assert (meta.status, meta.stop_cause) == ("refusal", "refusal")
    assert events[1].event_type == "refusal" and not events[1].is_turn_final


def test_a_truncated_essay_is_kept_and_flagged_as_a_defect(tmp_path):
    meta, events, _, _ = run(tmp_path, [completion(stop_reason="max_tokens")])
    assert meta.status == "complete"
    assert events[1].is_turn_final
    assert any("COLLECTION DEFECT" in (e.text or "") for e in events)


def test_transient_errors_are_retried(tmp_path):
    meta, events, _, _ = run(tmp_path, [BackendError("blip"), completion()])
    assert meta.status == "complete"
    assert any("retrying" in (e.text or "") for e in events)


def test_a_persistent_error_ends_the_run_as_error(tmp_path):
    meta, _, _, _ = run(tmp_path, [BackendError("x")] * 3)
    assert (meta.status, meta.stop_cause) == ("error", "error")


def test_model_unavailable_is_not_retried(tmp_path):
    meta, _, record, _ = run(tmp_path, [ModelUnavailable("gone"), completion()])
    assert (meta.status, meta.assistant_turns) == ("error", 0)
    assert len(record["sent"]) == 1


def test_a_usage_limit_leaves_the_run_running(tmp_path):
    with pytest.raises(UsageLimit):
        run(tmp_path, [UsageLimit("window")])
    meta = json.loads((tmp_path / "runs" / "essay" / "smoke" / "e05" / "r3"
                       / "meta.json").read_text())
    assert meta["status"] == "running"


def test_a_mismatched_seed_is_refused(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        run_essay_session(model_key="smoke", seed_id="e01", cfg=cfg(),
                          runs_root=tmp_path, seed=get_essay_seed("e02"),
                          session_factory=lambda **k: None)
