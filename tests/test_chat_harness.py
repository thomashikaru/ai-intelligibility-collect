"""Unit tests for the chat turn loop, against scripted backend sessions.

These cover the things a silent bug would poison downstream: the transcript schema,
`is_turn_final` marking, cumulative token accounting, and every stop condition.
"""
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
from ai_intelligibility_collect.harness.chat import run_chat_session
from ai_intelligibility_collect.harness.human_sim import HumanSimulator
from ai_intelligibility_collect.schema import RunMeta, TranscriptEvent
from ai_intelligibility_collect.seeds import ChatSeed

pytestmark = pytest.mark.usefixtures("fake_backend")

SEED = ChatSeed(
    seed_id="t01",
    topic="picking up a new hobby as an adult",
    opening_message="okay hear me out. i'm 40 and i want to learn guitar",
    persona="curious adult, lowercase",
)


def cfg(**overrides) -> RunConfig:
    base = dict(
        backend="pi",
        target_output_tokens=1000,
        max_assistant_turns=10,
        human_sim_max_tokens=500,
        assistant_max_tokens_chat=8000,
        max_usd_per_run=15.0,
        concurrency=1,
    )
    base.update(overrides)
    return RunConfig(**base)


def completion(text="reply", output_tokens=100, stop_reason="end_turn",
               model_api_id="claude-haiku-4-5", **overrides) -> Completion:
    """A completion shaped like the CLI's, including `modelUsage` — which is what cost is
    computed from, so a stub without it would make every budget assertion vacuous."""
    fields = dict(
        text=text,
        stop_reason=stop_reason,
        usage={
            "input_tokens": 500, "output_tokens": output_tokens,
            "cache_creation_input_tokens": 10, "cache_read_input_tokens": 20,
            "thinking_tokens": 40,
        },
        model_reported=model_api_id,
        cost_usd=0.002,
        session_id="sess",
        raw={"uuid": "u1", "duration_ms": 4200, "max_output_tokens_reported": 32000,
             "total_cost_usd": 0.002,
             "modelUsage": {model_api_id: {
                 "inputTokens": 500, "outputTokens": output_tokens,
                 "cacheCreationInputTokens": 10, "cacheReadInputTokens": 20,
                 "costUSD": 0.002, "maxOutputTokens": 32000}}},
    )
    fields.update(overrides)
    return Completion(**fields)


class ScriptedSession:
    """A backend session driven by a queue of Completions or Exceptions."""

    def __init__(self, script, session_id="assistant-session", effort=None, on_send=None):
        self.script = list(script)
        self.session_id = session_id
        self.effort = effort
        self.sent = []
        self._on_send = on_send

    def send(self, user_text):
        if self._on_send is not None:
            self._on_send()
        self.sent.append(user_text)
        nxt = self.script.pop(0) if self.script else completion()
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    # Mirrors ClaudeCodeSession.request_config(), which meta.json reads.
    def request_config(self):
        return {
            "tools": "none",
            "cli_session_id": self.session_id,
            "thinking": "cli_default",
            "effort": self.effort or "cli_default",
        }

    def archive_cli_session(self, dest, remove_original=True):
        return None


def harness(tmp_path, assistant_script, sim_texts=None, run_cfg=None, **kwargs):
    """Run the loop with scripted sides. Sim replies default to an endless supply."""
    sim_script = [completion(text=t, output_tokens=20, model_api_id="claude-sonnet-4-6")
                  for t in (sim_texts or [])]

    def session_factory(**_):
        return ScriptedSession(assistant_script)

    def simulator_factory(seed, model_api_id, cwd, effort=None, **_):
        session = ScriptedSession(sim_script or [completion(text="tell me more", output_tokens=20,
                                                  model_api_id="claude-sonnet-4-6")] * 50,
                                  session_id="sim-session", effort=effort)
        return HumanSimulator(session=session, seed=seed)

    return run_chat_session(
        model_key="smoke",
        seed_id="t01",
        rep=1,
        cfg=run_cfg or cfg(),
        runs_root=tmp_path / "runs",
        seed=SEED,
        session_factory=session_factory,
        simulator_factory=simulator_factory,
        sleep=lambda _s: None,
        archive_cli_sessions=False,
        **kwargs,
    )


def read_transcript(tmp_path) -> list[TranscriptEvent]:
    path = tmp_path / "runs" / "chat" / "smoke" / "t01" / "r1" / "transcript.jsonl"
    return [TranscriptEvent(**json.loads(line)) for line in path.read_text().splitlines()]


def read_meta(tmp_path) -> RunMeta:
    path = tmp_path / "runs" / "chat" / "smoke" / "t01" / "r1" / "meta.json"
    return RunMeta(**json.loads(path.read_text()))


def test_stops_on_token_target_and_accounts_cumulatively(tmp_path):
    meta = harness(tmp_path, [completion(output_tokens=400)] * 5, run_cfg=cfg(target_output_tokens=1000))

    assert meta.stop_cause == "token_target"
    assert meta.status == "complete"
    assert meta.assistant_turns == 3          # 400 + 400 + 400 >= 1000
    assert meta.total_output_tokens == 1200

    events = read_transcript(tmp_path)
    assistant_events = [e for e in events if e.role == "assistant"]
    assert [e.cum_output_tokens for e in assistant_events] == [400, 800, 1200]
    assert meta.total_output_tokens == sum(e.output_tokens for e in assistant_events)


def test_stops_on_turn_cap(tmp_path):
    meta = harness(
        tmp_path, [completion(output_tokens=10)] * 20,
        run_cfg=cfg(target_output_tokens=1_000_000, max_assistant_turns=4),
    )
    assert meta.stop_cause == "turn_cap"
    assert meta.assistant_turns == 4


def test_seed_opens_the_conversation_without_a_simulator_call(tmp_path):
    harness(tmp_path, [completion()] * 3, run_cfg=cfg(max_assistant_turns=2, target_output_tokens=10**9))
    events = read_transcript(tmp_path)

    first = events[0]
    assert first.role == "human_sim" and first.turn_idx == 1
    assert first.text == SEED.opening_message
    assert first.is_turn_final is False


def test_every_assistant_reply_is_turn_final_in_chat(tmp_path):
    """With --tools "" a call is exactly one assistant turn, so nothing can follow the
    text within the turn (extract_chat.py semantics)."""
    harness(tmp_path, [completion()] * 5, run_cfg=cfg(max_assistant_turns=3, target_output_tokens=10**9))
    events = read_transcript(tmp_path)

    assistant_events = [e for e in events if e.role == "assistant"]
    assert len(assistant_events) == 3
    assert all(e.is_turn_final for e in assistant_events)
    assert not any(e.is_turn_final for e in events if e.role != "assistant")


def test_turn_indices_pair_human_and_assistant(tmp_path):
    harness(tmp_path, [completion()] * 5, run_cfg=cfg(max_assistant_turns=3, target_output_tokens=10**9))
    events = [e for e in read_transcript(tmp_path) if e.role in ("human_sim", "assistant")]

    assert [(e.role, e.turn_idx) for e in events] == [
        ("human_sim", 1), ("assistant", 1),
        ("human_sim", 2), ("assistant", 2),
        ("human_sim", 3), ("assistant", 3),
    ]


def test_conversation_text_is_shuttled_between_the_two_sides(tmp_path):
    """Role transposition is structural under this backend: what the assistant said must
    arrive as the simulator's user message, and vice versa."""
    assistant_script = [completion(text="reply one"), completion(text="reply two")]
    sent_to_sim, sent_to_assistant = [], []

    def session_factory(**_):
        s = ScriptedSession(assistant_script)
        sent_to_assistant.append(s.sent)
        return s

    def simulator_factory(seed, model_api_id, cwd, **_):
        s = ScriptedSession([completion(text="human says hi", output_tokens=20)] * 5, "sim")
        sent_to_sim.append(s.sent)
        return HumanSimulator(session=s, seed=seed)

    run_chat_session(
        model_key="smoke", seed_id="t01", cfg=cfg(max_assistant_turns=2, target_output_tokens=10**9),
        runs_root=tmp_path / "runs", seed=SEED,
        session_factory=session_factory, simulator_factory=simulator_factory,
        sleep=lambda _s: None, archive_cli_sessions=False,
    )

    assert sent_to_assistant[0][0] == SEED.opening_message
    assert sent_to_assistant[0][1] == "human says hi"
    assert "reply one" in sent_to_sim[0][0]


def test_refusal_ends_the_run_and_is_kept_out_of_the_corpus(tmp_path):
    meta = harness(tmp_path, [completion(), completion(text="I can't help with that.",
                                                       stop_reason="refusal")])

    assert meta.status == "refusal" and meta.stop_cause == "refusal"
    assert meta.assistant_turns == 2

    refusals = [e for e in read_transcript(tmp_path) if e.event_type == "refusal"]
    assert len(refusals) == 1
    assert refusals[0].is_turn_final is False, "a refusal is not the language under study"


def test_truncated_reply_is_kept_and_the_run_continues(tmp_path):
    meta = harness(
        tmp_path,
        [completion(stop_reason="max_tokens", output_tokens=50)] * 3 + [completion(output_tokens=50)],
        run_cfg=cfg(max_assistant_turns=4, target_output_tokens=10**9),
    )
    assert meta.status == "complete" and meta.assistant_turns == 4

    events = read_transcript(tmp_path)
    truncated = [e for e in events if e.stop_reason == "max_tokens"]
    assert len(truncated) == 3
    assert all(e.is_turn_final and e.text for e in truncated)
    notes = [e for e in events if e.event_type == "note" and "truncated" in (e.text or "")]
    assert len(notes) == 3


def test_budget_cap_kills_the_run(tmp_path):
    meta = harness(
        tmp_path, [completion(output_tokens=200_000)] * 5,
        run_cfg=cfg(max_usd_per_run=0.5, target_output_tokens=10**9, max_assistant_turns=10),
    )
    assert meta.status == "budget_cap" and meta.stop_cause == "budget_cap"
    assert meta.usd_estimate > 0.5

    kills = [e for e in read_transcript(tmp_path) if e.event_type == "budget_kill"]
    assert len(kills) == 1


def test_budget_cap_stops_before_crossing_not_after(tmp_path):
    """The cap must bound spend, not report on it.

    The post-turn check alone can only notice an overrun it has already paid for — in
    collection a $25 cap reached $26.31 (pilot run, 2026-08-24). With the
    pre-turn check the run stops while it is still under, so the final estimate honours
    the number the user set.
    """
    per_turn = harness(
        tmp_path / "one", [completion(output_tokens=20_000)],
        run_cfg=cfg(max_usd_per_run=10**6, target_output_tokens=10**9, max_assistant_turns=1),
    ).usd_estimate
    assert per_turn > 0

    cap = per_turn * 3.5  # room for three turns, not four
    meta = harness(
        tmp_path / "many", [completion(output_tokens=20_000)] * 10,
        run_cfg=cfg(max_usd_per_run=cap, target_output_tokens=10**9, max_assistant_turns=10),
    )

    assert meta.status == "budget_cap" and meta.stop_cause == "budget_cap"
    assert meta.usd_estimate <= cap, "the cap was crossed before the run stopped"
    assert meta.assistant_turns == 3

    kills = [e for e in read_transcript(tmp_path / "many") if e.event_type == "budget_kill"]
    assert len(kills) == 1 and "stopping before turn" in (kills[0].text or "")


def test_transient_backend_errors_are_retried(tmp_path):
    meta = harness(
        tmp_path,
        [BackendError("blip"), BackendError("blip"), completion()],
        run_cfg=cfg(max_assistant_turns=1, target_output_tokens=10**9),
    )
    assert meta.status == "complete" and meta.assistant_turns == 1

    retries = [e for e in read_transcript(tmp_path) if "backend error" in (e.text or "")]
    assert len(retries) == 2


def test_persistent_backend_error_ends_the_run_as_error(tmp_path):
    meta = harness(tmp_path, [BackendError("down")] * 3)
    assert meta.status == "error" and meta.stop_cause == "error"
    assert "down" in meta.error


def test_model_unavailable_is_not_retried(tmp_path):
    meta = harness(tmp_path, [ModelUnavailable("no such model"), completion()])
    assert meta.status == "error"
    assert meta.assistant_turns == 0


def test_usage_limit_propagates_and_leaves_status_running(tmp_path):
    """The window ended, not the run — the orchestrator decides when to rerun."""
    with pytest.raises(UsageLimit):
        harness(tmp_path, [completion(), UsageLimit("limit reached, resets at 5pm")])

    meta = read_meta(tmp_path)
    assert meta.status == "running" and meta.finished_at is None
    assert "limit reached" in meta.error
    # the completed turn survived the crash
    assert any(e.role == "assistant" for e in read_transcript(tmp_path))


def test_meta_is_written_before_the_first_model_call(tmp_path):
    """A run killed mid-flight must be detectable, not indistinguishable from a fresh
    directory — so meta.json exists, marked "running", before any tokens are spent."""
    seen = {}

    def probe():
        path = tmp_path / "runs" / "chat" / "smoke" / "t01" / "r1" / "meta.json"
        seen.setdefault("at_first_send", json.loads(path.read_text()) if path.exists() else None)

    def session_factory(**_):
        return ScriptedSession([completion()], on_send=probe)

    run_chat_session(
        model_key="smoke", seed_id="t01", cfg=cfg(max_assistant_turns=1),
        runs_root=tmp_path / "runs", seed=SEED, session_factory=session_factory,
        simulator_factory=lambda seed, model_api_id, cwd, **_: HumanSimulator(
            session=ScriptedSession([completion(text="hi", output_tokens=5)] * 3, "sim"), seed=seed),
        sleep=lambda _s: None, archive_cli_sessions=False,
    )
    assert seen["at_first_send"] is not None
    assert seen["at_first_send"]["status"] == "running"
    assert seen["at_first_send"]["finished_at"] is None


def test_rerun_retires_the_previous_attempt(tmp_path):
    harness(tmp_path, [completion()] * 3, run_cfg=cfg(max_assistant_turns=1))
    harness(tmp_path, [completion()] * 3, run_cfg=cfg(max_assistant_turns=1))

    parent = tmp_path / "runs" / "chat" / "smoke" / "t01"
    retired = [p for p in parent.iterdir() if p.name.startswith("r1.failed-")]
    assert len(retired) == 1
    assert (retired[0] / "transcript.jsonl").exists(), "the partial record is evidence, not litter"


def test_meta_records_the_condition_and_the_wrapper(tmp_path):
    meta = harness(tmp_path, [completion()] * 3, run_cfg=cfg(max_assistant_turns=1))

    assert meta.run_id == "chat-smoke-t01-r1"
    assert meta.backend == "pi" and meta.track == "paper"
    assert meta.model_reported == "claude-haiku-4-5"
    rc = meta.request_config
    assert rc["tools"] == "none"
    assert rc["thinking"].startswith("medium")
    assert rc["human_sim"]["thinking"] == "off"
    assert rc["max_output_tokens_reported"] == 32000
    assert rc["human_sim"]["effort"] == "low"
    assert rc["stopping_rule"]["target_output_tokens"] == cfg(max_assistant_turns=1).target_output_tokens
    assert rc["tool_version"] == meta.cli_version


def test_usage_totals_split_assistant_from_simulator(tmp_path):
    meta = harness(
        tmp_path, [completion(output_tokens=100)] * 4,
        run_cfg=cfg(max_assistant_turns=3, target_output_tokens=10**9),
    )
    totals = meta.usage_totals
    assert totals["assistant"]["output_tokens"] == 300
    assert totals["assistant"]["thinking_tokens"] == 120
    assert totals["human_sim"]["output_tokens"] == 40   # 2 simulator turns of 20
    assert totals["cli_reported_usd"] > 0


def test_per_turn_token_kinds_are_recorded_for_the_cost_ledger(tmp_path):
    harness(tmp_path, [completion()] * 3, run_cfg=cfg(max_assistant_turns=2, target_output_tokens=10**9))
    assistant_events = [e for e in read_transcript(tmp_path) if e.role == "assistant"]

    for e in assistant_events:
        assert e.input_tokens == 500
        assert e.cache_creation_input_tokens == 10
        assert e.cache_read_input_tokens == 20
        assert e.thinking_tokens == 40
        assert e.duration_ms == 4200


def test_cli_results_sidecar_captures_raw_call_metadata(tmp_path):
    harness(tmp_path, [completion()] * 3, run_cfg=cfg(max_assistant_turns=2, target_output_tokens=10**9))
    path = tmp_path / "runs" / "chat" / "smoke" / "t01" / "r1" / "cli_results.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]

    sides = [r["side"] for r in records]
    assert sides.count("assistant") == 2 and sides.count("human_sim") == 1
    assert all("total_cost_usd" in r and "duration_ms" in r for r in records)


def test_simulator_fallback_is_logged_and_the_run_survives(tmp_path):
    def simulator_factory(seed, model_api_id, cwd, **_):
        return HumanSimulator(
            session=ScriptedSession([completion(text="", output_tokens=1)] * 10, "sim"), seed=seed
        )

    meta = run_chat_session(
        model_key="smoke", seed_id="t01",
        cfg=cfg(max_assistant_turns=3, target_output_tokens=10**9),
        runs_root=tmp_path / "runs", seed=SEED,
        session_factory=lambda **_: ScriptedSession([completion()] * 5),
        simulator_factory=simulator_factory,
        sleep=lambda _s: None, archive_cli_sessions=False,
    )
    assert meta.status == "complete" and meta.assistant_turns == 3

    events = read_transcript(tmp_path)
    assert any("fell back" in (e.text or "") for e in events)
    human_turns = [e for e in events if e.role == "human_sim" and e.turn_idx > 1]
    assert all(e.text for e in human_turns), "a fallback still produces a real message"
