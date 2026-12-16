"""Unit tests for the Pi backend, driven by the recorded LM Studio probe captures.

The fixtures are real `pi --mode json -p` output from 2026-09-01 (pi 0.84.3, LM Studio
on loopback): `pi_stream_chat.jsonl` is a tool-less turn with a thinking block and full
usage; `pi_stream_tools.jsonl` is a three-message agent episode (write -> read -> reply).
The matching `pi_session_*.jsonl` files are the session files those runs persisted, so
the entry-id mapping is tested against the real alignment problem, not a synthetic one.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_intelligibility_collect.backends.base import (
    BackendError,
    EpisodeBudgetExceeded,
    ModelUnavailable,
    UsageLimit,
)
from ai_intelligibility_collect.backends.pi import (
    ISOLATION_FLAGS,
    PiRuntime,
    PiSession,
    _EntryIdMap,
    adapt_message,
    classify_pi_error,
    map_stop_reason,
    normalize_pi_usage,
)
from ai_intelligibility_collect.harness.code import TurnCapture

FIXTURES = Path(__file__).parent / "fixtures"

CHAT_SESSION_ID = "e0cc648f-4927-4dcf-abf2-cbe5ec16615e"
TOOLS_SESSION_ID = "7c9e6679-7425-40de-963d-1a1b2c3d4e5f"


def load_events(name: str) -> list[dict]:
    return [json.loads(line) for line in (FIXTURES / name).read_text().splitlines()]


def make_session(tmp_path: Path, session_id: str, session_fixture: str, **overrides) -> PiSession:
    session_dir = tmp_path / "pi_sessions"
    session_dir.mkdir(parents=True, exist_ok=True)
    # The glob contract: pi names session files <stamp>_<session-id>.jsonl.
    (session_dir / f"2026-09-01T00-00-00-000Z_{session_id}.jsonl").write_text(
        (FIXTURES / session_fixture).read_text()
    )
    runtime = PiRuntime(
        run_dir=tmp_path, agent_dir=tmp_path / "pi_agent", session_dir=session_dir,
    )
    fields = dict(
        runtime=runtime, provider="stub", model_api_id="stub-model",
        system_prompt="You are a terse assistant.", cwd=tmp_path / "cwd",
        session_id=session_id, max_tokens=8192,
    )
    fields.update(overrides)
    return PiSession(**fields)


# --- usage normalization ---------------------------------------------------------------

def test_normalize_pi_usage_maps_reasoning_and_cache_split():
    usage = normalize_pi_usage({
        "input": 100, "output": 50, "cacheRead": 30, "cacheWrite": 20,
        "cacheWrite1h": 5, "reasoning": 12, "totalTokens": 200,
    })
    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50
    assert usage["cache_read_input_tokens"] == 30
    assert usage["cache_creation_input_tokens"] == 20
    assert usage["cache_creation_1h_input_tokens"] == 5
    assert usage["cache_creation_5m_input_tokens"] == 15  # the un-flagged remainder
    assert usage["thinking_tokens"] == 12


def test_normalize_pi_usage_tolerates_missing_fields():
    usage = normalize_pi_usage({"input": 1, "output": 2, "totalTokens": 3})
    assert usage["thinking_tokens"] == 0
    assert usage["cache_creation_5m_input_tokens"] == 0


# --- stop reasons and errors -----------------------------------------------------------

def test_stop_reason_mapping():
    assert map_stop_reason({"stopReason": "stop"}, ()) == "end_turn"
    assert map_stop_reason({"stopReason": "length"}, ()) == "max_tokens"
    assert map_stop_reason({"stopReason": "toolUse"}, ()) == "tool_use"


def test_vendor_refusal_marker_maps_to_refusal():
    msg = {"stopReason": "error", "rawStopReason": "refusal", "errorMessage": ""}
    assert map_stop_reason(msg, ("refusal",)) == "refusal"
    msg = {"stopReason": "stop", "rawStopReason": "PROHIBITED_CONTENT"}
    assert map_stop_reason(msg, ("prohibited_content",)) == "refusal"


def test_error_classification():
    assert isinstance(classify_pi_error("HTTP 429: rate limit exceeded"), UsageLimit)
    assert isinstance(classify_pi_error("insufficient balance on account"), UsageLimit)
    assert isinstance(classify_pi_error("model gpt-9 does not exist"), ModelUnavailable)
    err = classify_pi_error("connection reset by peer")
    assert isinstance(err, BackendError)
    assert not isinstance(err, (UsageLimit, ModelUnavailable))


def test_retry_after_is_parsed_into_reset_epoch():
    err = classify_pi_error("HTTP 429 too many requests; Retry-After: 90")
    assert isinstance(err, UsageLimit)
    assert err.resets_at_epoch is not None


# --- Bedrock error mapping ---------------------------------------------------------------
#
# The messages are as pi-ai formats them: `formatBedrockError` prefixes the modeled
# exception name ("Throttling error: …", "Validation error: …"). The exact wording of the
# per-minute vs daily split is not pinned here; what is pinned is that a throttle
# is never a plain retryable BackendError and never a lost run.

BEDROCK_ERRORS = [
    ("Throttling error: Too many requests, please wait before trying again.",
     UsageLimit, 60),
    ("Throttling error: Too many tokens, please wait before trying again.",
     UsageLimit, 60),
    ("ThrottlingException: rate exceeded", UsageLimit, 60),
    # A daily quota does not reopen in a minute, so no per-minute hint is attached and
    # the orchestrator's 15/30/60 ladder takes over.
    ("Throttling error: you have exceeded the daily token limit for this model.",
     UsageLimit, None),
    ("Validation error: The provided model identifier is invalid.",
     ModelUnavailable, None),
    ("Internal server error: the service encountered an unexpected condition",
     BackendError, None),
]


@pytest.mark.parametrize("text,kind,backoff", BEDROCK_ERRORS)
def test_bedrock_errors_map_to_the_harness_taxonomy(text, kind, backoff):
    err = classify_pi_error(text)
    assert isinstance(err, kind)
    assert getattr(err, "backoff_s", None) == backoff
    if kind is BackendError and not isinstance(err, (UsageLimit, ModelUnavailable)):
        assert "Internal server error" in str(err)


def test_an_explicit_retry_after_outranks_the_per_minute_rule_of_thumb():
    """Bedrock sends no Retry-After today, which is why the rule of thumb exists. If one
    ever arrives it is a real number from the provider and must win — otherwise a
    two-hour wait would be rounded down to a minute and retried into the same wall."""
    err = classify_pi_error("Throttling error: too many requests; Retry-After: 300")
    assert isinstance(err, UsageLimit)
    assert err.resets_at_epoch is not None
    assert err.backoff_s is None


# --- event adaptation ------------------------------------------------------------------

def test_adapt_assistant_message_preserves_block_order():
    events = load_events("pi_stream_tools.jsonl")
    first_assistant = next(
        e["message"] for e in events
        if e["type"] == "message_end" and e["message"]["role"] == "assistant"
    )
    adapted = adapt_message(first_assistant, "id1")
    assert adapted["type"] == "assistant"
    assert adapted["parent_tool_use_id"] is None
    kinds = [b["type"] for b in adapted["message"]["content"]]
    assert kinds == ["thinking", "tool_use"]
    tool = adapted["message"]["content"][1]
    assert tool["name"] == "write"
    assert tool["input"] == {"content": "hi there\n", "path": "hello.txt"}
    assert tool["id"] == "725560367"


def test_adapt_tool_result_message():
    events = load_events("pi_stream_tools.jsonl")
    result = next(
        e["message"] for e in events
        if e["type"] == "message_end" and e["message"]["role"] == "toolResult"
    )
    adapted = adapt_message(result, "id2")
    assert adapted["type"] == "user"
    block = adapted["message"]["content"][0]
    assert block["type"] == "tool_result"
    assert block["tool_use_id"] == "725560367"
    assert block["is_error"] is False


def test_user_prompt_messages_yield_no_event():
    assert adapt_message({"role": "user", "content": [{"type": "text", "text": "hi"}]}, "x") is None


# --- entry-id mapping ------------------------------------------------------------------

def test_entry_ids_come_from_the_session_file(tmp_path):
    session = make_session(tmp_path, TOOLS_SESSION_ID, "pi_session_tools.jsonl")
    events = load_events("pi_stream_tools.jsonl")
    adapted, completion = session._completion(events, 1234, _EntryIdMap(session.session_file()))

    # The tools session file's message entries, in order (captured 2026-09-01):
    # user 2198c4c5, assistant dcc9080b, toolResult 7c05bdfa, assistant db99987e,
    # toolResult 56c57402, assistant 0de3e65d. Note assistant db99987e shares its
    # millisecond timestamp with toolResult 7c05bdfa — the role in the key is what
    # keeps the alignment right.
    assert [e["uuid"] for e in adapted] == [
        "dcc9080b", "7c05bdfa", "db99987e", "56c57402", "0de3e65d",
    ]
    assert completion.raw["uuid"] == "0de3e65d"


def test_unpersisted_messages_get_synthetic_ids(tmp_path):
    id_map = _EntryIdMap(None)
    assert id_map.id_for({"role": "assistant", "timestamp": 42}) == "ts42"


# --- completion assembly ---------------------------------------------------------------

def test_chat_turn_completion(tmp_path):
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    events = load_events("pi_stream_chat.jsonl")
    adapted, completion = session._completion(events, 900, _EntryIdMap(session.session_file()))

    assert completion.text == "Hello, Ada."
    assert completion.stop_reason == "end_turn"
    assert completion.usage["input_tokens"] == 143
    assert completion.usage["output_tokens"] == 46
    assert completion.usage["thinking_tokens"] == 39
    assert completion.model_reported == "qwen/qwen3.8-27b"
    assert completion.cost_usd is None  # ai_intelligibility_collect.pricing is the single cost authority
    assert completion.raw["duration_ms"] == 900
    assert completion.raw["max_output_tokens_reported"] == 8192
    mu = completion.raw["modelUsage"]["qwen/qwen3.8-27b"]
    assert mu["inputTokens"] == 143 and mu["outputTokens"] == 46


def test_episode_usage_sums_across_assistant_messages(tmp_path):
    session = make_session(tmp_path, TOOLS_SESSION_ID, "pi_session_tools.jsonl")
    events = load_events("pi_stream_tools.jsonl")
    _adapted, completion = session._completion(events, 5000, _EntryIdMap(session.session_file()))

    assert completion.usage["input_tokens"] == 1404 + 1446 + 1477
    assert completion.usage["output_tokens"] == 27 + 19 + 20
    assert completion.text == "The file `hello.txt` contains the line: `hi there`."
    assert completion.raw["assistant_messages"] == 3


# --- the adapter feeding TurnCapture (the harness's consumer) --------------------------

def test_adapted_episode_through_turn_capture(tmp_path):
    session = make_session(tmp_path, TOOLS_SESSION_ID, "pi_session_tools.jsonl")
    events = load_events("pi_stream_tools.jsonl")
    adapted, completion = session._completion(events, 5000, _EntryIdMap(session.session_file()))

    capture = TurnCapture(turn_idx=1, session_log="pi_session.jsonl")
    for event in adapted:
        capture.feed(event)

    assert [r["event_type"] for r in capture.rows] == [
        "tool_use", "tool_result", "tool_use", "tool_result", "message",
    ]
    assert capture.tool_calls == 2
    # The closing text block is turn-final (extract_chat.py semantics).
    assert capture.turn_final_index == 4
    assert capture.rows[4]["raw_ref"] == "pi_session.jsonl#0de3e65d"
    assert "hi there" in capture.rows[3]["text"]  # the read tool's result


def test_turn_ending_on_a_tool_call_has_no_turn_final_reply(tmp_path):
    session = make_session(tmp_path, TOOLS_SESSION_ID, "pi_session_tools.jsonl")
    events = load_events("pi_stream_tools.jsonl")
    adapted, _ = session._completion(events, 5000, _EntryIdMap(session.session_file()))

    capture = TurnCapture(turn_idx=1)
    for event in adapted[:-1]:  # drop the closing prose message
        capture.feed(event)
    assert capture.turn_final_index is None


# --- command construction --------------------------------------------------------------

def test_command_carries_every_isolation_flag(tmp_path):
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    cmd = session._build_command(prompt_in_argv=True, prompt="hello there")

    for flag in ISOLATION_FLAGS:
        assert flag in cmd, flag
    assert set(ISOLATION_FLAGS) == {
        "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-themes",
        "--no-context-files", "--no-approve",
    }, "the isolation flag set is part of the condition; changing it changes the run"
    assert cmd[:4] == ["pi", "--mode", "json", "-p"]
    assert "--no-tools" in cmd  # tools_enabled defaults to False
    assert cmd[cmd.index("--provider") + 1] == "stub"
    assert cmd[cmd.index("--model") + 1] == "stub-model"
    assert cmd[cmd.index("--thinking") + 1] == "medium"
    assert cmd[cmd.index("--session-id") + 1] == CHAT_SESSION_ID
    # The measured stdin trap: the prompt must sit after `--`, as the last arguments.
    assert cmd[-2:] == ["--", "hello there"]
    assert cmd[cmd.index("--system-prompt") + 1] == "You are a terse assistant."


def test_code_setting_command_keeps_tools_and_default_prompt(tmp_path):
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl",
                           tools_enabled=True, system_prompt=None)
    cmd = session._build_command(prompt_in_argv=True, prompt="fix the bug")
    assert "--no-tools" not in cmd
    assert "--system-prompt" not in cmd


def test_the_sandbox_prefix_wraps_the_whole_command(tmp_path):
    """In the sandboxed code setting the sandbox goes on at the top of the process tree,
    because macOS permits no nested profiles. So `sandbox-exec` has to be argv[0], with pi
    and every tool it spawns underneath it."""
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl",
                           tools_enabled=True, system_prompt=None)
    session.runtime.command_prefix = ("/usr/bin/sandbox-exec", "-f", "/x/sandbox_macos.sb")
    cmd = session._build_command(prompt_in_argv=True, prompt="fix the bug")

    assert cmd[:3] == ["/usr/bin/sandbox-exec", "-f", "/x/sandbox_macos.sb"]
    assert cmd[3] == "pi"
    assert session.request_config()["command_prefix"] == list(session.runtime.command_prefix)


def test_request_config_records_the_isolation_flags(tmp_path):
    """Chat isolation under Pi is these flags rather than a recorded capability probe, so
    the run's own meta.json is where the evidence lives."""
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    assert session.request_config()["isolation_flags"] == list(ISOLATION_FLAGS)
    assert session.request_config()["command_prefix"] == []


def test_oversized_prompt_moves_to_stdin(tmp_path):
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    cmd = session._build_command(prompt_in_argv=False, prompt="x")
    assert "--" not in cmd  # prompt arrives over the stdin pipe instead


def test_unknown_thinking_level_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl",
                     thinking="turbo")


# --- archive ---------------------------------------------------------------------------

def test_archive_session_copies_the_file_and_releases_the_runtime(tmp_path):
    closed = []
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    session.runtime.on_close = lambda: closed.append(True)

    dest = tmp_path / "run" / "pi_session_assistant.jsonl"
    out = session.archive_session(dest)
    assert out == dest and dest.exists()
    assert dest.read_text() == (FIXTURES / "pi_session_chat.jsonl").read_text()
    assert closed == [True]
    # The original stays inside the run directory (no external state to clean).
    assert session.session_file() is not None


def test_archive_session_with_no_file_still_releases_the_runtime(tmp_path):
    closed = []
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    session.session_id = "00000000-0000-0000-0000-000000000000"  # matches no file
    session.runtime.on_close = lambda: closed.append(True)
    assert session.archive_session(tmp_path / "x.jsonl") is None
    assert closed == [True]


# --- request_config --------------------------------------------------------------------

def test_request_config_records_the_condition(tmp_path):
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    rc = session.request_config()
    assert rc["model"] == "stub-model"
    assert rc["provider"] == "stub"
    assert rc["tools"] == "none"
    assert rc["thinking"] == "medium"
    assert rc["pi_session_id"] == CHAT_SESSION_ID
    assert rc["system_prompt_sha256"] != "pi_default"

    agent = make_session(tmp_path / "b", CHAT_SESSION_ID, "pi_session_chat.jsonl",
                         tools_enabled=True, system_prompt=None)
    rc = agent.request_config()
    assert rc["tools"] == "pi_default"
    assert rc["system_prompt_sha256"] == "pi_default"


# --- within-episode budget guard ------------------------------------------------------

FAKE_STREAM_SCRIPT = """\
import json, sys, time
for i in range(2):
    print(json.dumps({"type": "message_end", "message": {
        "role": "assistant", "timestamp": i,
        "usage": {"input": 10, "output": 100},
        "content": [{"type": "text", "text": "x"}], "stopReason": "stop"}}), flush=True)
"""


def _fake_pi(tmp_path: Path, tail: str) -> Path:
    script = tmp_path / "fake_pi.py"
    script.write_text(FAKE_STREAM_SCRIPT + tail + "\n")
    return script


def test_run_turn_parses_streamed_events_and_skips_garbage(tmp_path):
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    script = _fake_pi(tmp_path, 'print("not json", flush=True)')
    session._build_command = lambda in_argv, prompt: [__import__("sys").executable, str(script)]

    events, _stderr, _ms = session._run_turn("go", None)
    assert [e["type"] for e in events] == ["message_end", "message_end"]


def test_episode_guard_aborts_the_episode_mid_stream(tmp_path):
    import sys
    import time as time_mod

    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    # After the two guarded messages the fake wedges for two minutes: only a
    # mid-stream kill gets the test out fast, which is the property under test.
    script = _fake_pi(tmp_path, "time.sleep(120)")
    session._build_command = lambda in_argv, prompt: [sys.executable, str(script)]

    seen: list[tuple[str, dict]] = []

    def guard(model_api_id: str, usage: dict) -> str | None:
        seen.append((model_api_id, dict(usage)))
        total = sum(u["output_tokens"] for _, u in seen)
        return f"over at {total}" if total > 150 else None

    session.episode_guard = guard
    started = time_mod.monotonic()
    with pytest.raises(EpisodeBudgetExceeded, match="over at 200"):
        session._run_turn("go", None)
    assert time_mod.monotonic() - started < 60  # killed, not waited out

    # The guard saw normalized usage, once per assistant message, with the session's
    # model id as the fallback when the message names none.
    assert [u["output_tokens"] for _, u in seen] == [100, 100]
    assert seen[0][1]["input_tokens"] == 10
    assert seen[0][0] == "stub-model"


def test_episode_budget_abort_replays_the_partial_episode(tmp_path):
    session = make_session(tmp_path, TOOLS_SESSION_ID, "pi_session_tools.jsonl")

    def boom(user_text, timeout_s):
        raise EpisodeBudgetExceeded("cap crossed")

    session._run_turn = boom
    got: list[dict] = []
    with pytest.raises(EpisodeBudgetExceeded):
        session.send_streaming("go", on_event=got.append)
    # Same salvage contract as a timeout: the session file's events reach the caller.
    assert got, "partial episode was not replayed"
    blocks = [b for e in got for b in e["message"]["content"]]
    assert any(b.get("type") == "tool_use" for b in blocks)


def test_request_config_records_the_episode_guard(tmp_path):
    session = make_session(tmp_path, CHAT_SESSION_ID, "pi_session_chat.jsonl")
    assert session.request_config()["episode_guard"] is False
    session.episode_guard = lambda model, usage: None
    assert session.request_config()["episode_guard"] is True
