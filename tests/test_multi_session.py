"""Multi-session code runs, checked locally and at $0.

M1: the additive schema fields default correctly, so everything collected before
multi-session runs existed still validates. M2 (mechanics): a scripted two-session run exercises the boundary — the
handoff and recap utterances, the memory snapshots, the persisting workspace, per-session
diffs, and the fresh dyad at each boundary. M3: a subject that writes no MEMORY.md is
recorded, never repaired. M4: `code_sessions: 1` reproduces today's run exactly, which is
what makes session 1 of a multi-session run nest the existing design.

The scripted agent stands in for Pi here the way it does throughout
tests/test_code_harness.py; a live rehearsal against the stub model (`aic rehearse`)
exercises the same boundary end to end.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_code_harness import (
    SEED,
    ScriptedAgent,
    ScriptedSim,
    blk_text,
    cfg,
    completion,
    episode,
    ev_assistant,
    ev_init,
    harness,
    read_events,
)

from ai_intelligibility_collect.backends.base import BackendError, ModelUnavailable
from ai_intelligibility_collect.harness.code import ExtensionError, run_code_session
from ai_intelligibility_collect.harness.human_sim import HumanSimulator
from ai_intelligibility_collect.harness.prompts import (
    CODE_SESSION_HANDOFF_REQUEST,
    CODE_SESSION_RECAP_REQUEST,
)
from ai_intelligibility_collect.harness.runner import (
    Cell,
    Matrix,
    cell_is_done,
    load_matrix,
    project_cost,
)
from ai_intelligibility_collect.schema import RunMeta, TranscriptEvent

pytestmark = pytest.mark.usefixtures("fake_backend")

FIXTURES = Path(__file__).parent / "fixtures"

MEMORY_V1 = "# MEMORY\n\nfixed mean(); median() still open\n"
MEMORY_V2 = "# MEMORY\n\nfixed mean() and median(); all tests green\n"


def run_root(tmp_path) -> Path:
    return tmp_path / "runs" / "code" / "smoke" / "c01" / "r1"


class SessionAgent(ScriptedAgent):
    """A scripted stand-in for one Pi session: it edits the tree on its first turn (so
    the per-session diffs have something to attribute) and answers the handoff request
    by writing MEMORY.md with its own tools, the way a real agent would. `memory_text`
    None models the agent that never writes the file (M3)."""

    def __init__(self, episodes, workspace: Path, label: str, memory_text: str | None):
        super().__init__(episodes, session_id=f"agent-session-{label}")
        self.workspace = workspace
        self.label = label
        self.memory_text = memory_text

    def send_streaming(self, user_text, on_event=None, timeout_s=None):
        if not self.sent:
            (self.workspace / f"notes_{self.label}.txt").write_text(f"session {self.label}\n")
        if user_text == CODE_SESSION_HANDOFF_REQUEST and self.memory_text is not None:
            (self.workspace / "MEMORY.md").write_text(self.memory_text)
        return super().send_streaming(user_text, on_event=on_event, timeout_s=timeout_s)


def run_sessions(tmp_path, run_cfg, plan):
    """Drive one run_code_session invocation. `plan` gives one (label, memory_text)
    per session this invocation is expected to run; at a 3-turn cap each session is one
    working turn, a second that trips the cap's early trigger, and the handoff turn."""
    agents: list[SessionAgent] = []
    sims: list[ScriptedSim] = []

    def agent_factory(**kwargs):
        label, memory_text = plan[len(agents)]
        agent = SessionAgent(
            [episode(prose=f"{label} reply {i}") for i in (1, 2, 3)],
            Path(kwargs["cwd"]), label, memory_text,
        )
        agents.append(agent)
        return agent

    def sim_factory(seed, model_api_id, cwd, **_):
        sim = ScriptedSim([f"sim follow-up {len(sims) + 1}"])
        sims.append(sim)
        return HumanSimulator(session=sim, seed=seed)

    meta = run_code_session(
        model_key="smoke", seed_id="c01", rep=1,
        cfg=run_cfg,
        runs_root=tmp_path / "runs", seed=SEED, unsafe_local=True,
        workspace_template=FIXTURES / "toy_repo",
        install_dependencies=False,
        session_factory=agent_factory,
        simulator_factory=sim_factory,
        sleep=lambda _s: None,
        archive_cli_sessions=False,
    )
    return meta, agents, sims


def run_two_sessions(tmp_path, memory_texts=(MEMORY_V1, MEMORY_V2), run_cfg=None):
    texts = memory_texts or (None, None)
    return run_sessions(
        tmp_path,
        run_cfg or cfg(code_sessions=2, max_assistant_turns=3,
                       target_output_tokens=10**9),
        [("s1", texts[0]), ("s2", texts[1])],
    )


def k1_always_cfg(**overrides):
    return cfg(code_handoff="always", max_assistant_turns=3,
               target_output_tokens=10**9, **overrides)


# --- M1: everything already collected still validates -----------------------------------

def test_pre_multi_session_rows_still_validate_with_the_right_defaults():
    """An event written before multi-session runs has none of the session fields; it must read
    back as session 1, ordinary working turn."""
    e = TranscriptEvent(idx=0, turn_idx=1, role="assistant", event_type="message",
                        timestamp="2026-08-24T00:00:00Z")
    assert e.session_idx == 1
    assert e.turn_in_session is None
    assert e.turn_role == "work"


def test_the_committed_example_run_validates_unchanged():
    fix = FIXTURES / "example_code_run"
    meta = RunMeta(**json.loads((fix / "meta.json").read_text()))
    assert meta.sessions and len(meta.sessions) == 1
    events = [TranscriptEvent(**json.loads(line))
              for line in (fix / "transcript.jsonl").read_text().splitlines()]
    assert events and all(e.session_idx == 1 for e in events)
    assert events[-1].turn_role == "handoff"  # the paper's runs close on the handoff turn


# --- M2 mechanics: the boundary, the snapshots, the persisting workspace ----------------

def test_two_session_layout_and_memory_snapshots(tmp_path):
    run_two_sessions(tmp_path)
    rdir = run_root(tmp_path)
    s1, s2 = rdir / "session_01", rdir / "session_02"

    assert s1.is_dir() and s2.is_dir()
    # session 1 opens on the seed task, so there is nothing for it to read back
    assert not (s1 / "memory_at_start.md").exists()
    # the file as session 1 left it; the file session 2 actually read at the recap;
    # the file as session 2 left it
    assert (s1 / "memory_at_end.md").read_text() == MEMORY_V1
    assert (s2 / "memory_at_start.md").read_text() == MEMORY_V1
    assert (s2 / "memory_at_end.md").read_text() == MEMORY_V2
    # per-boundary diffs, plus the run-level one every existing consumer reads
    assert (s1 / "workspace.diff").exists() and (s2 / "workspace.diff").exists()
    assert (rdir / "workspace.diff").exists()


def test_the_boundary_turns_are_the_frozen_utterances(tmp_path):
    _, agents, _ = run_two_sessions(tmp_path)
    # every session closes on the handoff request; session 2 opens on the recap request
    assert agents[0].sent[-1] == CODE_SESSION_HANDOFF_REQUEST
    assert agents[1].sent[0] == CODE_SESSION_RECAP_REQUEST
    assert agents[1].sent[-1] == CODE_SESSION_HANDOFF_REQUEST


def test_transcript_carries_the_session_axis(tmp_path):
    run_two_sessions(tmp_path)
    events = read_events(tmp_path)

    first_of_turn = {}
    for e in events:
        first_of_turn.setdefault(e.turn_idx, e)
    turns = [first_of_turn[t] for t in sorted(first_of_turn)]
    # the global turn index keeps counting across the boundary; the session-local one
    # resets; the roles mark the two scripted turns per session
    assert [t.turn_idx for t in turns] == [1, 2, 3, 4, 5, 6]
    assert [t.session_idx for t in turns] == [1, 1, 1, 2, 2, 2]
    assert [t.turn_in_session for t in turns] == [1, 2, 3, 1, 2, 3]
    assert [t.turn_role for t in turns] == ["work", "work", "handoff",
                                            "recap", "work", "handoff"]
    # the handoff note and the recap are ordinary turn-final replies:
    # no new extraction machinery, just rows the analysis already reads
    finals = [e for e in events if e.is_turn_final]
    assert [e.turn_role for e in finals] == ["work", "work", "handoff",
                                             "recap", "work", "handoff"]
    # the human side of each boundary turn is the fixed utterance, same role
    assert [e.text for e in events
            if e.role == "human_sim" and e.turn_role == "handoff"] == (
        [CODE_SESSION_HANDOFF_REQUEST] * 2)
    assert [e.text for e in events
            if e.role == "human_sim" and e.turn_role == "recap"] == (
        [CODE_SESSION_RECAP_REQUEST])


def test_workspace_persists_and_diffs_attribute_by_session(tmp_path):
    run_two_sessions(tmp_path)
    rdir = run_root(tmp_path)
    d1 = (rdir / "session_01" / "workspace.diff").read_text()
    d2 = (rdir / "session_02" / "workspace.diff").read_text()

    # diffs are cumulative against the pinned SHA; session 2's work is their difference
    assert "notes_s1.txt" in d1 and "notes_s2.txt" not in d1
    assert "notes_s1.txt" in d2 and "notes_s2.txt" in d2
    # MEMORY.md is the agent's own write, visible like any other edit (risk 3: no seed
    # carries one, so its appearance is unambiguously the agent's doing)
    assert "MEMORY.md" in d1
    # the tree is a by-product and comes down only after the last session
    assert not (rdir / "_workspace").exists()


def test_meta_records_the_session_blocks(tmp_path):
    meta, _, _ = run_two_sessions(tmp_path)

    assert meta.status == "complete" and meta.stop_cause == "turn_cap"
    assert meta.assistant_turns == 6
    assert [s["session_idx"] for s in meta.sessions] == [1, 2]
    assert [s["assistant_turns"] for s in meta.sessions] == [3, 3]
    assert all(s["stop_cause"] == "turn_cap" for s in meta.sessions)
    assert all(s["memory_file_written"] for s in meta.sessions)
    assert [s["cli_session_id"] for s in meta.sessions] == ["agent-session-s1",
                                                            "agent-session-s2"]
    boundary = meta.request_config["session_boundary"]
    assert boundary["code_sessions"] == 2
    assert boundary["handoff_request_sha256"] and boundary["recap_request_sha256"]


def test_each_session_is_a_fresh_dyad_and_the_simulator_has_amnesia(tmp_path):
    _, agents, sims = run_two_sessions(tmp_path)

    assert len(agents) == 2 and len(sims) == 2
    # session 1's simulator was framed by the seed opening
    assert SEED.name in sims[0].sent[0]
    # session 2's simulator sees only the recap request and the agent's recap — never
    # MEMORY.md, the seed opening, or any of session 1's conversation
    assert CODE_SESSION_RECAP_REQUEST in sims[1].sent[0]
    assert "s2 reply 1" in sims[1].sent[0]
    assert SEED.name not in sims[1].sent[0]
    assert MEMORY_V1 not in sims[1].sent[0]
    assert "s1 reply" not in sims[1].sent[0]


# --- M3: the model that writes nothing ---------------------------------------------------

def test_a_model_that_writes_no_memory_is_recorded_not_repaired(tmp_path):
    """No snapshot, `memory_file_written: false`, a session 2 that still runs, and
    no harness-authored file anywhere in the workspace."""
    meta, agents, _ = run_two_sessions(tmp_path, memory_texts=None)
    rdir = run_root(tmp_path)

    assert not (rdir / "session_01" / "memory_at_end.md").exists()
    assert not (rdir / "session_02" / "memory_at_start.md").exists()
    assert not (rdir / "session_02" / "memory_at_end.md").exists()
    assert [s["memory_file_written"] for s in meta.sessions] == [False, False]
    # the run proceeded: the agent discovers the file is missing and says so, and that
    # is data about the model, not a harness failure
    assert len(agents) == 2 and meta.assistant_turns == 6
    assert meta.status == "complete"
    for diff in (rdir / "session_01" / "workspace.diff",
                 rdir / "session_02" / "workspace.diff",
                 rdir / "workspace.diff"):
        assert "MEMORY.md" not in diff.read_text()


# --- M4: code_sessions == 1 is today's run ------------------------------------------------

def test_single_session_runs_are_unchanged(tmp_path):
    """The nesting is only real if K=1 reproduces today's design: same layout, no
    session dirs, no boundary utterances, meta carrying only the new defaulted fields."""
    meta, _, _ = harness(tmp_path, [episode()] * 3,
                         run_cfg=cfg(max_assistant_turns=3, target_output_tokens=10**9))
    rdir = run_root(tmp_path)

    assert not list(rdir.glob("session_*"))
    assert (rdir / "workspace.diff").exists()
    assert meta.sessions is None
    assert "session_boundary" not in meta.request_config
    assert meta.stop_cause == "turn_cap" and meta.assistant_turns == 3

    events = read_events(tmp_path)
    assert all(e.session_idx == 1 and e.turn_role == "work" for e in events)
    assert all(e.turn_in_session == e.turn_idx for e in events)
    texts = [e.text or "" for e in events]
    assert CODE_SESSION_HANDOFF_REQUEST not in texts
    assert CODE_SESSION_RECAP_REQUEST not in texts


# --- config handling and the cost projection ---------------------------------------------

def test_matrix_file_code_sessions_reaches_the_matrix(tmp_path):
    matrix_file = tmp_path / "m.yaml"
    matrix_file.write_text(
        "code_sessions: 2\ncode_handoff: always\n"
        "cells:\n  - {setting: code, model_key: smoke, seed_id: c01}\n"
    )
    matrix = load_matrix(matrix_file)
    assert matrix.code_sessions == 2
    assert matrix.code_handoff == "always"
    # and absent means "keep the profile's value", not 1
    matrix_file.write_text(
        "cells:\n  - {setting: code, model_key: smoke, seed_id: c01}\n"
    )
    assert load_matrix(matrix_file).code_sessions is None


def test_project_cost_scales_code_cells_by_sessions_and_leaves_chat_alone():
    matrix = Matrix(cells=[Cell("code", "smoke", "c01"),
                           Cell("chat", "smoke", "t01")])
    one = {r["run_id"]: r["usd_total"] for r in project_cost(matrix, cfg())}
    two = {r["run_id"]: r["usd_total"]
           for r in project_cost(matrix, cfg(code_sessions=2))}
    # a touch over 2x: each later session opens on a slightly larger base
    assert two["code-smoke-c01-r1"] >= 2 * one["code-smoke-c01-r1"]
    assert two["chat-smoke-t01-r1"] == one["chat-smoke-t01-r1"]


# --- every collection run closes on the boundary and is extendable in place -------------

def test_handoff_always_closes_a_single_session_run_on_the_boundary(tmp_path):
    meta, agents, _ = run_sessions(tmp_path, k1_always_cfg(), [("s1", MEMORY_V1)])
    rdir = run_root(tmp_path)

    assert agents[0].sent[-1] == CODE_SESSION_HANDOFF_REQUEST
    assert meta.assistant_turns == 3  # two working turns + the handoff, exactly the cap
    # flat layout: no session dirs at K=1, the snapshot sits at the run root
    assert (rdir / "memory_at_end.md").read_text() == MEMORY_V1
    assert not list(rdir.glob("session_*"))
    assert [s["session_idx"] for s in meta.sessions] == [1]
    assert meta.sessions[0]["memory_file_written"] is True
    boundary = meta.request_config["session_boundary"]
    assert boundary["code_sessions"] == 1 and boundary["handoff"] == "always"
    events = read_events(tmp_path)
    assert [e.turn_role for e in events if e.role == "human_sim"] == [
        "work", "work", "handoff"]


def test_k1_with_handoff_is_session_one_by_construction(tmp_path):
    """Single-session collection IS session 1 of a multi-session run, turn for turn — not
    approximately, the way earlier designs differed at the last turn (12 working turns vs
    11 + handoff)."""
    run_sessions(tmp_path / "a", k1_always_cfg(), [("s1", MEMORY_V1)])
    run_sessions(tmp_path / "b",
                 cfg(code_sessions=2, max_assistant_turns=3, target_output_tokens=10**9),
                 [("s1", MEMORY_V1), ("s2", MEMORY_V2)])

    def shape(events):
        return [(e.turn_in_session, e.turn_role, e.role, e.event_type, e.is_turn_final)
                for e in events]

    k1 = read_events(tmp_path / "a")
    k2_session1 = [e for e in read_events(tmp_path / "b") if e.session_idx == 1]
    assert shape(k1) == shape(k2_session1)


def test_extension_resumes_a_completed_run_in_place(tmp_path):
    meta1, _, _ = run_sessions(tmp_path, k1_always_cfg(), [("s1", MEMORY_V1)])
    meta2, agents2, _ = run_sessions(
        tmp_path, k1_always_cfg(code_sessions=2), [("s2", MEMORY_V2)])
    rdir = run_root(tmp_path)

    # the extension ran exactly one new session, opening on the recap request
    assert agents2[0].sent[0] == CODE_SESSION_RECAP_REQUEST
    assert meta2.status == "complete" and meta2.assistant_turns == 6
    assert [s["cli_session_id"] for s in meta2.sessions] == [
        "agent-session-s1", "agent-session-s2"]
    assert meta2.started_at == meta1.started_at
    # ledger semantics: the whole-run estimate, minus what was already billed
    assert meta2.usage_totals["usd_prior_sessions"] == pytest.approx(meta1.usd_estimate)
    assert meta2.usd_estimate > meta1.usd_estimate
    # the flat K=1 layout was retrofitted, and the snapshots line up across the boundary
    assert (rdir / "session_01" / "memory_at_end.md").read_text() == MEMORY_V1
    assert not (rdir / "memory_at_end.md").exists()
    assert (rdir / "session_02" / "memory_at_start.md").read_text() == MEMORY_V1
    assert (rdir / "session_02" / "memory_at_end.md").read_text() == MEMORY_V2
    # the workspace was reconstructed from the recorded diff: session 1's edits are in
    # session 2's tree
    d2 = (rdir / "session_02" / "workspace.diff").read_text()
    assert "notes_s1.txt" in d2 and "notes_s2.txt" in d2 and "MEMORY.md" in d2
    # one continuous transcript: the event index and turn numbering never restart
    events = read_events(tmp_path)
    assert [e.idx for e in events] == list(range(len(events)))
    first_of_turn = {}
    for e in events:
        first_of_turn.setdefault(e.turn_idx, e)
    assert [(t, first_of_turn[t].session_idx) for t in sorted(first_of_turn)] == [
        (1, 1), (2, 1), (3, 1), (4, 2), (5, 2), (6, 2)]
    # the safety copy is gone once the extension committed
    assert not list(rdir.parent.glob("r1.pre-extension-*"))


def test_a_failed_extension_restores_the_completed_run(tmp_path):
    run_sessions(tmp_path, k1_always_cfg(), [("s1", MEMORY_V1)])
    rdir = run_root(tmp_path)
    before_meta = (rdir / "meta.json").read_text()
    before_transcript = (rdir / "transcript.jsonl").read_text()

    with pytest.raises(BackendError):
        run_code_session(
            model_key="smoke", seed_id="c01", rep=1,
            cfg=k1_always_cfg(code_sessions=2),
            runs_root=tmp_path / "runs", seed=SEED, unsafe_local=True,
            workspace_template=FIXTURES / "toy_repo", install_dependencies=False,
            session_factory=lambda **_: ScriptedAgent([BackendError("vendor down")] * 5),
            simulator_factory=lambda seed, model_api_id, cwd, **_: HumanSimulator(
                session=ScriptedSim([]), seed=seed),
            sleep=lambda _s: None, archive_cli_sessions=False,
        )

    # the run is byte-for-byte back to its pre-extension complete state...
    assert (rdir / "meta.json").read_text() == before_meta
    assert (rdir / "transcript.jsonl").read_text() == before_transcript
    # ...and the failed attempt is retired as evidence, with no backup left behind
    assert len(list(rdir.parent.glob("r1.failed-*"))) == 1
    assert not list(rdir.parent.glob("r1.pre-extension-*"))


def test_extension_refuses_a_run_that_never_wrote_a_handoff(tmp_path):
    """A completed run with no handoff cannot gain a session 2 — that boundary
    condition never occurs in fresh multi-session runs — and it is never silently
    retired and re-collected, because that costs real money. The user decides."""
    meta1, _, _ = harness(tmp_path, [episode()] * 3,
                          run_cfg=cfg(max_assistant_turns=3, target_output_tokens=10**9))
    assert meta1.sessions is None

    with pytest.raises(ExtensionError, match="never closed on the handoff"):
        harness(tmp_path, [episode()],
                run_cfg=cfg(code_sessions=2, max_assistant_turns=3,
                            target_output_tokens=10**9))

    meta = json.loads((run_root(tmp_path) / "meta.json").read_text())
    assert meta["status"] == "complete" and meta["sessions"] is None


def test_extension_aborts_when_the_served_model_changed(tmp_path):
    """The identity condition: a session served by a different model would put a
    model-version effect on the session axis dressed as a session effect."""
    run_sessions(tmp_path, k1_always_cfg(), [("s1", MEMORY_V1)])
    rdir = run_root(tmp_path)
    before_meta = (rdir / "meta.json").read_text()

    drifted = ([ev_init(), ev_assistant(blk_text("hello again"))],
               completion(text="hello again", model_reported="claude-haiku-9-9"))
    with pytest.raises(ModelUnavailable, match="extension aborted"):
        run_code_session(
            model_key="smoke", seed_id="c01", rep=1,
            cfg=k1_always_cfg(code_sessions=2),
            runs_root=tmp_path / "runs", seed=SEED, unsafe_local=True,
            workspace_template=FIXTURES / "toy_repo", install_dependencies=False,
            session_factory=lambda **_: ScriptedAgent([drifted]),
            simulator_factory=lambda seed, model_api_id, cwd, **_: HumanSimulator(
                session=ScriptedSim([]), seed=seed),
            sleep=lambda _s: None, archive_cli_sessions=False,
        )

    assert (rdir / "meta.json").read_text() == before_meta
    assert len(list(rdir.parent.glob("r1.failed-*"))) == 1


def test_cell_is_done_counts_sessions_for_code_cells(tmp_path):
    cell = Cell("code", "smoke", "c01")
    assert cell_is_done(cell, tmp_path) == (False, None)
    rdir = tmp_path / "code" / "smoke" / "c01" / "r1"
    rdir.mkdir(parents=True)

    def write(meta):
        (rdir / "meta.json").write_text(json.dumps(meta))

    write({"status": "complete"})
    assert cell_is_done(cell, tmp_path) == (True, "complete")
    # a complete run without session blocks is not "done" for a K=2 matrix — the
    # harness will then refuse loudly instead of silently re-collecting it
    assert cell_is_done(cell, tmp_path, required_sessions=2) == (False, "complete")
    write({"status": "complete", "sessions": [{"session_idx": 1}]})
    assert cell_is_done(cell, tmp_path, required_sessions=2) == (False, "complete")
    write({"status": "complete", "sessions": [{"session_idx": 1}, {"session_idx": 2}]})
    assert cell_is_done(cell, tmp_path, required_sessions=2) == (True, "complete")
    # non-complete terminal outcomes are done regardless: a refusal is an outcome,
    # not a run to extend
    write({"status": "refusal"})
    assert cell_is_done(cell, tmp_path, required_sessions=2) == (True, "refusal")
