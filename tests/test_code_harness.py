"""Unit tests for code-setting event capture and the turn loop.

Driven by synthetic event sequences shaped like the real ones. The turn-final rule and the
token accounting are what the analysis and the cost ledger depend on.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_intelligibility_collect.backends.base import (
    BackendError,
    BackendTimeout,
    Completion,
    EpisodeBudgetExceeded,
    UsageLimit,
)
from ai_intelligibility_collect.config import RunConfig
from ai_intelligibility_collect.harness.code import (
    SANDBOX_ENV_VAR,
    SandboxGuardError,
    TurnCapture,
    check_sandbox,
    is_main_loop,
    run_code_session,
)
from ai_intelligibility_collect.harness.human_sim import HumanSimulator
from ai_intelligibility_collect.schema import RunMeta, TranscriptEvent
from ai_intelligibility_collect.seeds import CodeSeed

SEED = CodeSeed(
    seed_id="c01",
    name="alichtman/shallow-backup",
    url="https://github.com/alichtman/shallow-backup",
    sha="8fc823481d58c76b804e0ccf2d55c9777b76f65d",
    tarball_sha256="2eb8e25ce422b6eab9465fec09c3d639c8e2c3d4bdcf24c891ddd1fac1251c1d",
    language="python",
    loc=2143,
    license="MIT",
    stars=1334,
    domain="cli / file backup",
    install_cmd="pip install -e .",
    test_cmd="python -m pytest -q",
    test_output_summary="18 passed",
)


# --- stream event builders -------------------------------------------------------------

def ev_assistant(*blocks, parent=None, uuid="u-a"):
    return {
        "type": "assistant", "uuid": uuid, "parent_tool_use_id": parent,
        "message": {"role": "assistant", "content": list(blocks),
                    "usage": {"input_tokens": 10, "output_tokens": 3}},
    }


def ev_tool_result(tool_use_id="toolu_1", content="ok", parent=None, uuid="u-r"):
    return {
        "type": "user", "uuid": uuid, "parent_tool_use_id": parent,
        "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
        ]},
    }


def blk_text(text):
    return {"type": "text", "text": text}


def blk_tool_use(name="Read", input=None, id="toolu_1"):
    return {"type": "tool_use", "id": id, "name": name, "input": input or {"file_path": "a.py"}}


def ev_init(tools=("Read", "Edit", "Bash")):
    return {"type": "system", "subtype": "init", "tools": list(tools),
            "model": "claude-haiku-4-5", "permissionMode": "bypassPermissions",
            "mcp_servers": [], "plugins": []}


def ev_rate_limit(status="allowed", resets_at=1787253600):
    return {"type": "rate_limit_event", "rate_limit_info": {
        "status": status, "resetsAt": resets_at, "rateLimitType": "five_hour"}}


def completion(output_tokens=1200, stop_reason="end_turn", text="done", **overrides):
    fields = dict(
        text=text, stop_reason=stop_reason,
        usage={"input_tokens": 9000, "output_tokens": output_tokens,
               "cache_creation_input_tokens": 8700, "cache_read_input_tokens": 100,
               "thinking_tokens": 0},
        model_reported="claude-haiku-4-5", cost_usd=0.02, session_id="s",
        raw={"uuid": "res", "duration_ms": 65000, "max_output_tokens_reported": 32000,
             "num_turns": 8, "total_cost_usd": 0.02,
             # modelUsage, unlike `usage`, includes subagent work — and is what cost is
             # computed from, so it carries more output tokens than the top-level usage.
             "modelUsage": {"claude-haiku-4-5": {
                 "inputTokens": 9000, "outputTokens": output_tokens + 200,
                 "cacheCreationInputTokens": 8700, "cacheReadInputTokens": 100,
                 "costUSD": 0.02, "maxOutputTokens": 32000}}},
    )
    fields.update(overrides)
    return Completion(**fields)


# --- turn-final marking ---------------------------------------------------------------

def test_turn_ending_on_prose_marks_that_block_turn_final():
    cap = TurnCapture(1)
    for e in [ev_assistant(blk_text("Let me look.")),
              ev_assistant(blk_tool_use()),
              ev_tool_result(),
              ev_assistant(blk_text("Found two bugs; fixed both."))]:
        cap.feed(e)

    assert [r["event_type"] for r in cap.rows] == ["message", "tool_use", "tool_result", "message"]
    assert cap.turn_final_index == 3


def test_turn_ending_on_a_tool_call_has_no_turn_final_reply():
    """extract_chat.py's rule: prose followed by a tool call inside the same turn is not
    a turn-final reply. Such turns are valid data with no analysable reply."""
    cap = TurnCapture(1)
    for e in [ev_assistant(blk_text("Let me check the tests.")),
              ev_assistant(blk_tool_use(name="Bash")),
              ev_tool_result(content="3 failed")]:
        cap.feed(e)

    assert cap.turn_final_index is None


def test_only_the_last_prose_block_is_turn_final():
    cap = TurnCapture(1)
    for e in [ev_assistant(blk_text("first")), ev_assistant(blk_text("second"))]:
        cap.feed(e)
    assert cap.turn_final_index == 1


def test_subagent_output_is_ignored_entirely():
    """Blocks carrying parent_tool_use_id come from a nested agent. Counting them would
    put subagent prose in the corpus and could mark it turn-final."""
    cap = TurnCapture(1)
    cap.feed(ev_assistant(blk_text("main loop prose")))
    cap.feed(ev_assistant(blk_text("subagent prose"), parent="toolu_parent"))
    cap.feed(ev_tool_result(content="subagent result", parent="toolu_parent"))

    assert len(cap.rows) == 1
    assert cap.rows[0]["text"] == "main loop prose"
    assert cap.turn_final_index == 0


def test_is_main_loop_predicate():
    assert is_main_loop({"parent_tool_use_id": None})
    assert is_main_loop({})
    assert not is_main_loop({"parent_tool_use_id": "toolu_9"})


def test_empty_and_whitespace_prose_blocks_are_skipped():
    cap = TurnCapture(1)
    cap.feed(ev_assistant(blk_text("   "), blk_text("real prose")))
    assert [r["text"] for r in cap.rows] == ["real prose"]


def test_tool_payloads_are_truncated():
    cap = TurnCapture(1)
    cap.feed(ev_tool_result(content="x" * 9000))
    row = cap.rows[0]
    assert len(row["text"]) < 9000
    assert "truncated" in row["text"]


def test_tool_result_accepts_block_list_content():
    cap = TurnCapture(1)
    cap.feed(ev_tool_result(content=[{"type": "text", "text": "line one"}]))
    assert cap.rows[0]["text"] == "line one"


def test_rate_limit_events_are_captured_not_treated_as_content():
    cap = TurnCapture(1)
    cap.feed(ev_rate_limit())
    assert cap.rows == []
    assert cap.rate_limits[0]["resetsAt"] == 1787253600


def test_simulator_sees_prose_only():
    cap = TurnCapture(1)
    cap.feed(ev_assistant(blk_text("I found a bug in mean().")))
    cap.feed(ev_assistant(blk_tool_use(name="Edit", input={"old": "secret internals"})))
    cap.feed(ev_tool_result(content="diff applied, internals here"))
    cap.feed(ev_assistant(blk_text("Fixed it and tests pass.")))

    prose = cap.prose_for_simulator()
    assert prose == "I found a bug in mean().\n\nFixed it and tests pass."
    assert "internals" not in prose


def test_simulator_gets_a_placeholder_when_the_turn_produced_no_prose():
    cap = TurnCapture(1)
    cap.feed(ev_assistant(blk_tool_use()))
    assert "without saying anything" in cap.prose_for_simulator()


# --- sandbox guard --------------------------------------------------------------------

def test_sandbox_guard_refuses_by_default(monkeypatch):
    monkeypatch.delenv(SANDBOX_ENV_VAR, raising=False)
    with pytest.raises(SandboxGuardError, match="Refusing to run"):
        check_sandbox()


def test_sandbox_guard_accepts_the_sandbox_env_var(monkeypatch):
    monkeypatch.setenv(SANDBOX_ENV_VAR, "1")
    assert check_sandbox() == "sandboxed"


def test_sandbox_guard_accepts_an_explicit_local_override(monkeypatch):
    monkeypatch.delenv(SANDBOX_ENV_VAR, raising=False)
    assert check_sandbox(unsafe_local=True) == "unsafe_local"


def test_sandbox_guard_ignores_a_non_one_value(monkeypatch):
    monkeypatch.setenv(SANDBOX_ENV_VAR, "true")
    with pytest.raises(SandboxGuardError):
        check_sandbox()


# --- turn loop ------------------------------------------------------------------------

def cfg(**overrides) -> RunConfig:
    base = dict(
        backend="pi", target_output_tokens=2000, max_assistant_turns=3,
        human_sim_max_tokens=500, assistant_max_tokens_chat=8000,
        max_usd_per_run=15.0, concurrency=1, code_turn_timeout_s=1200,
    )
    base.update(overrides)
    return RunConfig(**base)


class ScriptedAgent:
    """Replays (events, completion) pairs, or raises."""

    def __init__(self, episodes, session_id="agent-session"):
        self.episodes = list(episodes)
        self.session_id = session_id
        self.sent = []

    def send_streaming(self, user_text, on_event=None, timeout_s=None):
        self.sent.append(user_text)
        nxt = self.episodes.pop(0) if self.episodes else ([ev_assistant(blk_text("ok"))], completion())
        if isinstance(nxt, Exception):
            raise nxt
        events, comp = nxt
        for e in events:
            if on_event:
                on_event(e)
        return events, comp

    def request_config(self):
        return {"tools": "cli_default", "cli_session_id": self.session_id,
                "thinking": "cli_default", "effort": "cli_default"}

    def archive_cli_session(self, dest, remove_original=True):
        return None


class ScriptedSim:
    def __init__(self, texts, session_id="sim"):
        self.texts = list(texts)
        self.session_id = session_id
        self.effort = "low"
        self.sent = []

    def send(self, user_text):
        self.sent.append(user_text)
        text = self.texts.pop(0) if self.texts else "can you double check the tests?"
        return Completion(
            text=text, stop_reason="end_turn",
            usage={"input_tokens": 50, "output_tokens": 25,
                   "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                   "thinking_tokens": 0},
            model_reported="claude-sonnet-4-6", cost_usd=0.001, session_id=self.session_id,
            raw={"uuid": "su"},
        )

    def request_config(self):
        return {"tools": "none", "cli_session_id": self.session_id,
                "thinking": "cli_default", "effort": self.effort}

    def archive_cli_session(self, dest, remove_original=True):
        return None


def harness(tmp_path, episodes, run_cfg=None, sim_texts=None, **kwargs):
    agent = ScriptedAgent(episodes)
    sim_session = ScriptedSim(sim_texts or [])

    return run_code_session(
        model_key="smoke", seed_id="c01", rep=1,
        cfg=run_cfg or cfg(), runs_root=tmp_path / "runs", seed=SEED,
        unsafe_local=True,
        workspace_template=Path(__file__).parent / "fixtures" / "toy_repo",
        install_dependencies=False,
        session_factory=lambda **_: agent,
        simulator_factory=lambda seed, model_api_id, cwd, **_: HumanSimulator(
            session=sim_session, seed=seed),
        sleep=lambda _s: None,
        archive_cli_sessions=False,
        **kwargs,
    ), agent, sim_session


def read_events(tmp_path) -> list[TranscriptEvent]:
    path = tmp_path / "runs" / "code" / "smoke" / "c01" / "r1" / "transcript.jsonl"
    return [TranscriptEvent(**json.loads(line)) for line in path.read_text().splitlines()]


def read_meta(tmp_path) -> RunMeta:
    path = tmp_path / "runs" / "code" / "smoke" / "c01" / "r1" / "meta.json"
    return RunMeta(**json.loads(path.read_text()))


def episode(prose="Fixed it.", tool_calls=1, output_tokens=1200, ends_on_tool=False):
    events = [ev_init()]
    for i in range(tool_calls):
        events += [ev_assistant(blk_tool_use(id=f"toolu_{i}")), ev_tool_result(f"toolu_{i}")]
    if not ends_on_tool:
        events.append(ev_assistant(blk_text(prose)))
    return events, completion(output_tokens=output_tokens, text=prose)


def test_opening_turn_states_the_task_and_the_test_command(tmp_path):
    meta, agent, _ = harness(tmp_path, [episode()], run_cfg=cfg(max_assistant_turns=1))

    opening = agent.sent[0]
    assert SEED.name in opening and SEED.language in opening
    assert SEED.test_cmd in opening
    assert read_events(tmp_path)[0].text == opening


def test_transcript_records_tool_events_and_one_turn_final_reply(tmp_path):
    harness(tmp_path, [episode(tool_calls=2)], run_cfg=cfg(max_assistant_turns=1))
    events = read_events(tmp_path)

    kinds = [e.event_type for e in events]
    assert kinds.count("tool_use") == 2
    assert kinds.count("tool_result") == 2
    finals = [e for e in events if e.is_turn_final]
    assert len(finals) == 1
    assert finals[0].role == "assistant" and finals[0].text == "Fixed it."


def test_turn_that_ends_on_a_tool_call_is_recorded_with_a_note(tmp_path):
    harness(tmp_path, [episode(ends_on_tool=True)], run_cfg=cfg(max_assistant_turns=1))
    events = read_events(tmp_path)

    assert not any(e.is_turn_final for e in events)
    notes = [e for e in events if e.event_type == "note" and "ended on a tool call" in (e.text or "")]
    assert len(notes) == 1


def test_turn_that_produces_nothing_is_not_described_as_ending_on_a_tool_call(tmp_path):
    """Observed live in the Stage LB3 rehearsal: the local model returned zero content
    on turn 2 (`stop_reason: max_tokens`, 0 output tokens), and the note said the turn
    "ended on a tool call" — an explanation the turn's own record contradicts. Both cases
    yield no turn-final reply, so only the note tells them apart."""
    harness(tmp_path, [([ev_init()], completion(output_tokens=0, text=""))],
            run_cfg=cfg(max_assistant_turns=1))
    events = read_events(tmp_path)

    assert not any(e.is_turn_final for e in events)
    notes = [e for e in events if e.event_type == "note"]
    assert len(notes) == 1
    assert "produced no content at all" in notes[0].text
    assert "ended on a tool call" not in notes[0].text


def test_token_accounting_uses_the_result_not_the_streamed_snapshots(tmp_path):
    """Streamed assistant events carry partial `usage` snapshots that repeat; only the
    terminal result reports the turn's real total."""
    meta, _, _ = harness(
        tmp_path,
        [episode(tool_calls=3, output_tokens=1500), episode(tool_calls=2, output_tokens=1500)],
        run_cfg=cfg(max_assistant_turns=2, target_output_tokens=10**9),
    )
    assert meta.total_output_tokens == 3000
    assert meta.usage_totals["assistant"]["output_tokens"] == 3000
    assert meta.usage_totals["tool_calls"] == 5

    closing = [e for e in read_events(tmp_path) if e.cum_output_tokens is not None]
    assert [e.cum_output_tokens for e in closing] == [1500, 3000]


def test_stopping_rule_counts_the_prose_the_corpus_gains_not_the_tool_traffic(tmp_path):
    """Recalibrated after the first measured code episode, which emitted 12,677 output
    tokens and 215 words of reply, so counting all output ended the run after one turn.
    Big episodes with short replies must therefore *not* trip the target."""
    meta, _, _ = harness(
        tmp_path, [episode(output_tokens=1200, prose="short reply")] * 5,
        run_cfg=cfg(target_output_tokens=2000, max_assistant_turns=5),
    )
    assert meta.stop_cause == "turn_cap"
    assert meta.assistant_turns == 5
    # 6,000 output tokens spent, well past the 2,000 target, and the run kept going.
    assert meta.total_output_tokens == 6000


def test_prose_target_still_stops_a_run_that_really_is_talking(tmp_path):
    long_reply = "word " * 1000  # ~1,270 estimated tokens per turn
    meta, _, _ = harness(
        tmp_path, [episode(output_tokens=50, prose=long_reply)] * 5,
        run_cfg=cfg(target_output_tokens=2000, max_assistant_turns=10),
    )
    assert meta.stop_cause == "token_target"
    assert meta.assistant_turns == 2
    assert meta.usage_totals["turn_final_prose_tokens_est"] >= 2000


def test_all_output_tokens_rule_is_still_available_for_reproducing_earlier_runs(tmp_path):
    meta, _, _ = harness(
        tmp_path, [episode(output_tokens=1200, prose="short reply")] * 5,
        run_cfg=cfg(target_output_tokens=2000, max_assistant_turns=10,
                    code_target_counts="all_output_tokens"),
    )
    assert meta.stop_cause == "token_target"
    assert meta.assistant_turns == 2


def test_turn_cap_stops_the_run(tmp_path):
    meta, _, _ = harness(
        tmp_path, [episode(output_tokens=10)] * 9,
        run_cfg=cfg(target_output_tokens=10**9, max_assistant_turns=3),
    )
    assert meta.stop_cause == "turn_cap" and meta.assistant_turns == 3


def test_simulator_drives_follow_up_turns_from_prose(tmp_path):
    _, agent, sim = harness(
        tmp_path,
        [episode(prose="I fixed mean() and median()."), episode(prose="Ran the tests, all green.")],
        run_cfg=cfg(max_assistant_turns=2, target_output_tokens=10**9),
        sim_texts=["can you explain the median fix?"],
    )
    assert "I fixed mean() and median()." in sim.sent[0]
    assert agent.sent[1] == "can you explain the median fix?"


def test_per_turn_timeout_keeps_the_partial_episode(tmp_path):
    """A cut-off episode is data about what the agent was doing, not something to discard."""
    partial = [ev_init(), ev_assistant(blk_tool_use()), ev_tool_result()]

    class TimingOutAgent(ScriptedAgent):
        def send_streaming(self, user_text, on_event=None, timeout_s=None):
            for e in partial:
                if on_event:
                    on_event(e)
            raise BackendTimeout("exceeded the 1200s per-turn timeout after 3 events")

    agent = TimingOutAgent([])
    meta = run_code_session(
        model_key="smoke", seed_id="c01", cfg=cfg(), runs_root=tmp_path / "runs",
        seed=SEED, unsafe_local=True,
        workspace_template=Path(__file__).parent / "fixtures" / "toy_repo",
        install_dependencies=False,
        session_factory=lambda **_: agent,
        simulator_factory=lambda seed, model_api_id, cwd, **_: HumanSimulator(
            session=ScriptedSim([]), seed=seed),
        sleep=lambda _s: None, archive_cli_sessions=False,
    )

    assert meta.status == "error" and meta.stop_cause == "error"
    events = read_events(tmp_path)
    assert any(e.event_type == "tool_use" for e in events), "partial episode must survive"
    assert any("per-turn timeout" in (e.text or "") for e in events)


def test_usage_limit_leaves_the_run_resumable(tmp_path):
    with pytest.raises(UsageLimit):
        harness(tmp_path, [episode(), UsageLimit("limit reached")],
                run_cfg=cfg(max_assistant_turns=5, target_output_tokens=10**9))

    meta = read_meta(tmp_path)
    assert meta.status == "running" and meta.finished_at is None


def test_persistent_backend_error_ends_the_run(tmp_path):
    meta, _, _ = harness(tmp_path, [BackendError("cli died")] * 3)
    assert meta.status == "error" and "cli died" in meta.error


def test_workspace_diff_is_written_and_the_tree_is_removed(tmp_path):
    harness(tmp_path, [episode()], run_cfg=cfg(max_assistant_turns=1))
    rdir = tmp_path / "runs" / "code" / "smoke" / "c01" / "r1"

    assert (rdir / "workspace.diff").exists()
    assert (rdir / "workspace.diffstat.txt").exists()
    assert not (rdir / "_workspace").exists(), "the working tree is a by-product, not data"


def test_meta_records_the_code_condition(tmp_path):
    meta, _, _ = harness(tmp_path, [episode()], run_cfg=cfg(max_assistant_turns=1))

    assert meta.run_id == "code-smoke-c01-r1"
    assert meta.setting == "code"
    rc = meta.request_config
    assert rc["system_prompt_sha256"] == "pi_default", "the default agent prompt is the condition"
    assert rc["sandbox_mode"] == "unsafe_local"
    assert rc["tools"] == ["Read", "Edit", "Bash"], "read back from the CLI's system/init"
    assert rc["workspace"]["test_cmd"] == SEED.test_cmd
    assert rc["workspace"]["base_sha"]
    assert rc["human_sim"]["sees"].startswith("prose only")


def test_run_refuses_without_sandbox_or_override(tmp_path, monkeypatch):
    monkeypatch.delenv(SANDBOX_ENV_VAR, raising=False)
    with pytest.raises(SandboxGuardError):
        run_code_session(
            model_key="smoke", seed_id="c01", cfg=cfg(),
            runs_root=tmp_path / "runs", seed=SEED,
            workspace_template=Path(__file__).parent / "fixtures" / "toy_repo",
        install_dependencies=False,
            session_factory=lambda **_: ScriptedAgent([]),
            archive_cli_sessions=False,
        )
    assert not (tmp_path / "runs").exists(), "nothing may be created before the guard passes"



# --- the pre-installed, offline environment --------------------------------------------

from ai_intelligibility_collect.harness.prompts import code_environment_note, code_opening_message  # noqa: E402
from ai_intelligibility_collect.harness.workspace import effective_test_cmd  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_backend")


class TestSandboxedEnvironmentIsDescribedToTheAgent:
    """Under the sandbox the agent has no network and a venv the login shell's PATH does
    not point at, so both facts have to be stated rather than discovered."""

    def test_leading_python_is_rewritten_to_the_venv(self):
        assert effective_test_cmd("python -m pytest -q", "./.venv/bin/python") == (
            "./.venv/bin/python -m pytest -q"
        )

    def test_every_flag_of_the_seeds_verified_command_survives(self):
        """Each seed was verified against its exact command; dropping a flag would
        change what the agent sees pass or fail."""
        assert effective_test_cmd("python -m pytest -q --no-cov", "./.venv/bin/python") == (
            "./.venv/bin/python -m pytest -q --no-cov"
        )
        assert effective_test_cmd(
            "python -m unittest discover -s test -p '*.py'", "./.venv/bin/python"
        ) == "./.venv/bin/python -m unittest discover -s test -p '*.py'"

    def test_node_commands_are_left_alone(self):
        assert effective_test_cmd("npm test", None) == "npm test"
        assert effective_test_cmd("npm run tests-only", "./.venv/bin/python") == (
            "npm run tests-only"
        )

    def test_no_venv_means_no_rewrite(self):
        assert effective_test_cmd("python -m pytest -q", None) == "python -m pytest -q"

    def test_the_note_is_omitted_when_nothing_was_installed(self):
        assert code_environment_note(None, installed=False) == ""

    def test_the_note_states_offline_and_where_the_deps_are(self):
        note = code_environment_note("./.venv/bin/python", installed=True)
        assert "no network access" in note
        assert "./.venv" in note

    def test_the_note_is_identical_across_seeds(self):
        """It must be a constant of the condition, not a per-condition hint."""
        a = code_opening_message("repo-a", "python", "./.venv/bin/python -m pytest",
                                 code_environment_note("./.venv/bin/python", installed=True))
        b = code_opening_message("repo-b", "python", "./.venv/bin/python -m pytest",
                                 code_environment_note("./.venv/bin/python", installed=True))
        tail_a = a.split("One thing:")[1]
        tail_b = b.split("One thing:")[1]
        assert tail_a == tail_b


# --- within-episode budget guard ------------------------------------------------------

def norm_usage(output_tokens=0, input_tokens=0):
    return {"input_tokens": input_tokens, "output_tokens": output_tokens,
            "cache_creation_input_tokens": 0, "cache_creation_5m_input_tokens": 0,
            "cache_creation_1h_input_tokens": 0, "cache_read_input_tokens": 0,
            "thinking_tokens": 0}


class GuardedAgent(ScriptedAgent):
    """Mimics the PiSession episode-guard contract: streams a tool exchange per
    scripted message, reports that message's normalized usage to the guard, and
    aborts the episode when the guard returns a reason."""

    episode_guard = None  # class attr opts into the harness's hasattr check

    def __init__(self, per_message_usage, fail_with=None):
        super().__init__([])
        self.per_message_usage = list(per_message_usage)
        self.fail_with = fail_with

    def send_streaming(self, user_text, on_event=None, timeout_s=None):
        self.sent.append(user_text)
        for i, usage in enumerate(self.per_message_usage):
            if on_event:
                on_event(ev_assistant(blk_tool_use(id=f"toolu_{i}"), uuid=f"ua{i}"))
                on_event(ev_tool_result(f"toolu_{i}", uuid=f"ur{i}"))
            if self.episode_guard is not None:
                reason = self.episode_guard("some-served-model-id", usage)
                if reason is not None:
                    raise EpisodeBudgetExceeded(reason)
        if self.fail_with is not None:
            raise self.fail_with
        return [], completion()


def guarded_harness(tmp_path, agent, run_cfg):
    sim_session = ScriptedSim([])
    return run_code_session(
        model_key="smoke", seed_id="c01", rep=1,
        cfg=run_cfg, runs_root=tmp_path / "runs", seed=SEED,
        unsafe_local=True,
        workspace_template=Path(__file__).parent / "fixtures" / "toy_repo",
        install_dependencies=False,
        session_factory=lambda **_: agent,
        simulator_factory=lambda seed, model_api_id, cwd, **_: HumanSimulator(
            session=sim_session, seed=seed),
        sleep=lambda _s: None,
        archive_cli_sessions=False,
    )


def test_within_episode_budget_kill_is_recorded_and_costed(tmp_path):
    # 5000 output tokens at smoke's list price (~$0.0275) against a $0.01 cap:
    # the guard fires on the first message, mid-episode.
    agent = GuardedAgent([norm_usage(output_tokens=5000)])
    meta = guarded_harness(tmp_path, agent, cfg(max_usd_per_run=0.01))

    assert meta.status == "budget_cap" and meta.stop_cause == "budget_cap"
    assert meta.assistant_turns == 0  # a cut-off turn is partial, like a timeout's
    # The aborted episode's spend is folded from the guard's buckets: the calls are
    # billed whether or not a Completion ever came back.
    assert meta.usage_totals["assistant"]["output_tokens"] == 5000
    assert meta.usd_estimate == pytest.approx(5000 * 5.50 / 1e6, rel=0.01)
    assert meta.usage_totals["tool_calls"] == 1

    events = read_events(tmp_path)
    kills = [e for e in events if e.event_type == "budget_kill"]
    assert len(kills) == 1 and "within-episode" in kills[0].text
    assert any(e.event_type == "tool_use" for e in events)  # partial episode kept


def test_guard_under_cap_lets_the_episode_finish(tmp_path):
    agent = GuardedAgent([norm_usage(output_tokens=10)])
    meta = guarded_harness(tmp_path, agent, cfg(max_assistant_turns=1))

    assert meta.status == "complete"
    # On a completed episode the Completion's usage is authoritative and the guard's
    # buckets are discarded — no double count.
    assert meta.usage_totals["assistant"]["output_tokens"] == completion().usage["output_tokens"]


def test_timeout_records_the_partial_episode_spend(tmp_path):
    # Before the guard existed, an episode cut off by the per-turn timeout vanished
    # from the totals entirely; its streamed usage must now be folded.
    agent = GuardedAgent([norm_usage(output_tokens=100)],
                         fail_with=BackendTimeout("wedged"))
    meta = guarded_harness(tmp_path, agent, cfg())

    assert meta.status == "error"
    assert meta.usage_totals["assistant"]["output_tokens"] == 100
    assert meta.usd_estimate > 0
    assert meta.usage_totals["tool_calls"] == 1
