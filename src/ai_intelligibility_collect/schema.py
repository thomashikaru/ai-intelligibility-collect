"""Schemas of a run's two main files, and where a run lives.

    runs/<setting>/<model_key>/<seed_id>/r<rep>/
        meta.json            RunMeta: what was run, how it ended, what it cost
        transcript.jsonl     one TranscriptEvent per line, in order
        workspace.diff       code runs only

docs/data_format.md describes every field.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

# The default runs-root, relative to the working directory (aic.yaml `runs_root`).
RUNS_ROOT = Path("runs")

# "essay": one assignment, one reply, no simulator and no tools.
Setting = Literal["chat", "code", "essay"]
RunStatus = Literal["running", "complete", "refusal", "budget_cap", "error"]
# "single_reply": an essay run ends after its one reply, by design.
StopCause = Literal["token_target", "turn_cap", "refusal", "budget_cap", "error",
                    "single_reply"]
# "text_completion": a base model continuing a plain-text transcript.
Backend = Literal["pi", "text_completion"]
AuthMode = Literal["api_key"]
# "paper": collected under the paper's design; "custom": any design field changed.
Track = Literal["paper", "custom"]

EventRole = Literal["human_sim", "assistant", "system_event"]
EventType = Literal[
    "message", "tool_use", "tool_result", "thinking_marker",
    "refusal", "error", "budget_kill",
    # Harness bookkeeping that is not a failure (a truncated reply, a simulator retry, a
    # fallback substitution), kept apart so it is never mistaken for an error.
    "note",
]


def run_id(setting: Setting, model_key: str, seed_id: str, rep: int) -> str:
    """e.g. run_id("chat", "opus-5", "t03", 1) -> "chat-opus-5-t03-r1" """
    return f"{setting}-{model_key}-{seed_id}-r{rep}"


def run_dir(setting: Setting, model_key: str, seed_id: str, rep: int, root: Path | None = None) -> Path:
    root = root if root is not None else RUNS_ROOT
    # Resolved here: pieces of this path travel into subprocesses whose working directory
    # is elsewhere (the agent's config dir, its session dir, the sandbox profile), and a
    # relative path would silently point somewhere else from there.
    return (root / setting / model_key / seed_id / f"r{rep}").resolve()


def meta_path(setting: Setting, model_key: str, seed_id: str, rep: int, root: Path | None = None) -> Path:
    return run_dir(setting, model_key, seed_id, rep, root=root) / "meta.json"


def transcript_path(setting: Setting, model_key: str, seed_id: str, rep: int, root: Path | None = None) -> Path:
    return run_dir(setting, model_key, seed_id, rep, root=root) / "transcript.jsonl"


def workspace_diff_path(setting: Setting, model_key: str, seed_id: str, rep: int, root: Path | None = None) -> Path:
    return run_dir(setting, model_key, seed_id, rep, root=root) / "workspace.diff"


class RunMeta(BaseModel):
    """One meta.json per run.

    request_config (free-form dict) is expected to carry, at minimum:
    system_prompt_sha256, tools (list[str] or the literal "none"),
    max_output_tokens_reported, thinking, cli_session_id.
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str
    setting: Setting
    model_key: str
    model_api_id: str
    model_reported: str | None = None
    # None only for essay runs, which have no simulator.
    human_sim_api_id: str | None
    seed_id: str
    rep: int
    status: RunStatus
    stop_cause: StopCause | None = None
    assistant_turns: int
    total_output_tokens: int
    usage_totals: dict
    usd_estimate: float
    started_at: str
    finished_at: str | None = None
    harness_version: str
    request_config: dict
    error: str | None = None

    backend: Backend
    auth_mode: AuthMode
    track: Track
    # The backend tool version string ("pi <v> / pi-ai <v> / node <v>").
    cli_version: str | None = None

    # Which data/registry/providers.yaml vendor served the subject. Defaults to
    # "anthropic" so meta.json files written before this field existed still validate.
    provider: str = "anthropic"

    # One block per session of a multi-session code run (session_idx, turns,
    # stop cause, memory_file_written, timestamps). None for single-session runs, so a
    # K=1 meta.json keeps the single-session shape and validates unchanged.
    sessions: list[dict] | None = None

    @model_validator(mode="after")
    def _run_id_matches_components(self) -> RunMeta:
        expected = run_id(self.setting, self.model_key, self.seed_id, self.rep)
        if self.run_id != expected:
            raise ValueError(f"run_id {self.run_id!r} != expected {expected!r} from components")
        return self


class TranscriptEvent(BaseModel):
    """One line of transcript.jsonl.

    is_turn_final is set by the harness at generation time: True on the assistant
    text event that
    closes a turn with no tool_use after it. In the chat setting every assistant
    message is turn-final; in the code setting only the last text block of a turn
    qualifies, and only if no tool_use follows it within that turn.
    """

    model_config = ConfigDict(extra="forbid")

    idx: int
    turn_idx: int
    role: EventRole
    event_type: EventType
    text: str | None = None
    is_turn_final: bool = False
    output_tokens: int | None = None
    cum_output_tokens: int | None = None
    stop_reason: str | None = None
    timestamp: str
    raw_ref: str | None = None

    # The cost ledger is broken down by token kind, and a full-matrix cost projection
    # needs a per-turn context-growth model, which is only estimable if input/cache
    # tokens are recorded per turn rather than summed per run. thinking_tokens is a
    # subset of output_tokens, not an addition to it.
    input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    thinking_tokens: int | None = None
    # Wall-clock for the call, for throughput reporting.
    duration_ms: int | None = None

    # Multi-session fields, defaulted so single-session transcripts validate
    # unchanged: a single-session run is session 1, and
    # every turn in it is an ordinary working turn. "handoff"/"recap" mark the two fixed
    # boundary turns of a multi-session code run; both the simulator utterance and the
    # agent's episode carry the turn's role.
    session_idx: int = 1
    turn_in_session: int | None = None
    turn_role: Literal["work", "recap", "handoff"] = "work"


def session_digests(events: list[TranscriptEvent]) -> dict[str, str]:
    """One content hash per session — the invariant that makes in-place extension safe.

    Extending a multi-session run resumes a collected code run *inside its own
    directory*: session 2 appends to the same `transcript.jsonl` and rewrites `meta.json`.
    A whole-file hash is therefore only ever true as of its own checkpoint and MUST change
    when K rises — which leaves it unable to distinguish a legitimate extension from an
    edit of already-published material.

    Hashing each session's events separately fixes that: session 1's digest is byte-stable
    across every later extension, so a K=1 checkpoint stays verifiable — and reproducible —
    from a K=2 or K=3 tree. A dataset freeze records these per checkpoint and the
    analysis extraction re-checks them, so both sides must canonicalise identically;
    that is why this lives here rather than in either caller.

    Canonical form is sorted-key JSON of the validated model, not the raw line, so
    re-serialising the same content cannot change the digest.
    """
    import hashlib
    import json as _json

    by_session: dict[int, list[str]] = {}
    for e in sorted(events, key=lambda x: x.idx):
        by_session.setdefault(e.session_idx, []).append(
            _json.dumps(e.model_dump(), sort_keys=True, default=str)
        )
    return {
        str(sid): hashlib.sha256("\n".join(lines).encode()).hexdigest()
        for sid, lines in sorted(by_session.items())
    }
