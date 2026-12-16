"""Code-setting run: the assistant is a real agent working in a cloned seed repo.

Unlike the chat setting, one human turn here spans a whole agent episode — many tool
calls, possibly several stretches of prose. The condition is deliberately "the model as
an agent, as the backend provides it": no system-prompt override, the backend's default
tool set, and the backend's own agent loop (Pi's minimal one). The harness supplies the
task, the follow-up turns, and the stopping rule.

Two things this module has to get right, because the downstream analysis trusts them:

* **Turn-final marking.** The extraction rule is that the final text block of an
  assistant turn counts only if no `tool_use` follows it within that turn. A turn that
  ends on a tool call therefore has *no* turn-final reply — valid data, recorded as a
  note. This is why events are buffered per turn and flushed when the turn's `result`
  arrives: the marking is not knowable until then.
* **Subagent output is not the assistant's turn.** Events carrying a `parent_tool_use_id`
  come from a nested agent, not the main loop. Marking one of those turn-final would put
  subagent prose into the analysed corpus, so only main-loop blocks are considered.

Token accounting comes from each turn's terminal `result.usage`, never from the per-message
`usage` on streamed assistant events — those are partial snapshots that repeat and
undercount (observed: two consecutive assistant events both reporting `output_tokens: 3`
on a turn whose result reported 510). The stopping rule counts all assistant output
tokens, tool calls included ("T total output tokens").

Multi-session runs: under `cfg.code_sessions > 1` a run is K
sessions of the stopping rule over one persisting workspace, each a fresh conversation on
both sides of the dyad. Every session closes with the fixed handoff request (the agent
writes `MEMORY.md`; the harness snapshots it and never backfills it), and every session
after the first opens with the fixed recap request against a simulator with amnesia.
`code_sessions: 1` is the ordinary single-session run — the K=1 control condition.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from .. import pricing
from ..backends.base import (
    BackendError,
    BackendTimeout,
    Completion,
    EpisodeBudgetExceeded,
    ModelUnavailable,
    UsageLimit,
)
from ..backends.providers import resolve_backend
from ..config import ModelRegistry, RunConfig, load_model_registry
from ..schema import RunMeta, TranscriptEvent
from ..schema import run_dir as run_dir_for
from ..schema import run_id as make_run_id
from ..seeds import CodeSeed, get_code_seed
from .chat import (
    RETRY_BACKOFF_S,
    _accumulate,
    _accumulate_model_usage,
    _empty_totals,
)
from .human_sim import HumanSimulator
from .prompts import (
    CODE_HUMAN_SIM_NO_PROSE_MESSAGE,
    CODE_HUMAN_SIM_PERSONA,
    CODE_SESSION_HANDOFF_REQUEST,
    CODE_SESSION_HANDOFF_REQUEST_SHA256,
    CODE_SESSION_RECAP_REQUEST,
    CODE_SESSION_RECAP_REQUEST_SHA256,
    HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE_SHA256,
    code_environment_note,
    code_human_sim_topic,
    code_opening_message,
)
from .sandbox import platform_fence, workspace_dir
from .transcript import (
    TranscriptWriter,
    harness_version,
    retire_existing_run_dir,
    utcnow,
    write_meta,
)
from .workspace import (
    InstallResult,
    Workspace,
    effective_test_cmd,
    init_workspace_from_directory,
    prepare_dependencies,
    prepare_workspace,
    restore_workspace_changes,
)

TOOL_TEXT_TRUNCATE_CHARS = 2000

SANDBOX_ENV_VAR = "AIC_SANDBOXED"

SANDBOX_REFUSAL = (
    "Refusing to run the code harness: it gives an agent write and shell access to this "
    "machine with permissions bypassed. Set AIC_SANDBOXED=1 (the `aic run` launcher "
    "does this only after verifying the sandbox is active) or pass --unsafe-local to "
    "accept the risk in a throwaway directory."
)


def rate_limit_info(event: dict) -> dict | None:
    """The limit state carried by a `rate_limit_event` stream event, if this is one."""
    if event.get("type") != "rate_limit_event":
        return None
    return event.get("rate_limit_info") or {}


class SandboxGuardError(RuntimeError):
    """The code harness was asked to run outside a sandbox without an explicit override."""


class ExtensionError(RuntimeError):
    """An existing completed run cannot be extended in place."""


def _extendable_prior(rdir: Path, cfg: RunConfig) -> RunMeta | None:
    """The completed run at `rdir` that this invocation should extend, or None for the
    ordinary retire-and-rerun path.

    Extension engages only when the prior run is `complete` and closed on the
    handoff request (its meta carries session blocks) with fewer sessions than
    `cfg.code_sessions` asks for. A completed run that never wrote a handoff raises
    instead of being silently retired: re-collecting it costs real money and a session 2
    bolted onto a boundary-less run is a condition fresh multi-session runs never
    produce, so both are a deliberate call for you to make.
    """
    meta_file = rdir / "meta.json"
    if not meta_file.exists():
        return None
    try:
        prior = RunMeta(**json.loads(meta_file.read_text()))
    except (OSError, ValueError, ValidationError):
        return None  # unreadable/partial: the retirement path preserves it as evidence
    if prior.status != "complete":
        return None
    prior_n = len(prior.sessions or [])
    if cfg.code_sessions > 1 and prior_n == 0:
        raise ExtensionError(
            f"{rdir} holds a completed run that never closed on the handoff request "
            f"(no session blocks in meta.json), so it cannot be extended to "
            f"code_sessions={cfg.code_sessions}: a boundary without a MEMORY.md is a "
            f"condition fresh multi-session runs never produce. Retire the "
            f"directory deliberately to collect a fresh run instead."
        )
    if 0 < prior_n < cfg.code_sessions:
        return prior
    return None


def check_sandbox(unsafe_local: bool = False) -> str:
    """Refuse to run unless `AIC_SANDBOXED=1` is set or a local override is explicit.

    Returns the mode for `meta.request_config` so a run collected unsandboxed is
    identifiable as such after the fact.
    """
    if os.environ.get(SANDBOX_ENV_VAR) == "1":
        return "sandboxed"
    if unsafe_local:
        return "unsafe_local"
    raise SandboxGuardError(SANDBOX_REFUSAL)


def _truncate(text: str, limit: int = TOOL_TEXT_TRUNCATE_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"… [truncated, {len(text)} chars total]"


def _block_text(block: dict) -> str:
    """Flatten a content block to text. Tool results arrive as a string or as a list of
    blocks depending on the tool, so both shapes have to be handled."""
    content = block.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return json.dumps(content) if content is not None else ""


# Characters per output token in assistant prose, measured over the 12 turn-final
# replies of an early chat run with Claude Sonnet 4.5: 3.94 overall,
# 3.59-4.21 per reply. Used only to decide when a code run has collected enough prose —
# a stopping rule needs a monotone, roughly calibrated estimate, not exact tokens, and
# the backend reports usage per turn rather than per content block, so no exact per-reply
# count exists to use instead.
CHARS_PER_TOKEN = 3.94


def estimate_prose_tokens(text: str | None) -> int:
    return int(len(text or "") / CHARS_PER_TOKEN)


def is_main_loop(event: dict) -> bool:
    """True for the agent's own turn, false for anything a subagent produced."""
    return event.get("parent_tool_use_id") is None


class TurnCapture:
    """Accumulates one agent episode's stream events into ordered transcript rows.

    Rows are (kind, fields) pairs held until the turn ends, because `is_turn_final`
    depends on what came *after* each text block.
    """

    def __init__(self, turn_idx: int, session_log: str = "cli_session.jsonl") -> None:
        self.turn_idx = turn_idx
        self.session_log = session_log
        self.rows: list[dict] = []
        self.prose: list[str] = []
        self.rate_limits: list[dict] = []
        self.tool_calls = 0

    def feed(self, event: dict) -> None:
        limit = rate_limit_info(event)
        if limit is not None:
            self.rate_limits.append(limit)
            return
        if event.get("type") not in ("assistant", "user") or not is_main_loop(event):
            return

        message = event.get("message") or {}
        blocks = message.get("content")
        if not isinstance(blocks, list):
            return

        for block in blocks:
            kind = block.get("type")
            if kind == "text":
                text = block.get("text") or ""
                if not text.strip():
                    continue
                self.prose.append(text)
                self.rows.append({
                    "role": "assistant", "event_type": "message", "text": text,
                    "raw_ref": f"{self.session_log}#{event.get('uuid')}",
                })
            elif kind == "tool_use":
                self.tool_calls += 1
                self.rows.append({
                    "role": "assistant", "event_type": "tool_use",
                    "text": _truncate(f"{block.get('name')} {json.dumps(block.get('input'))}"),
                    "raw_ref": f"{self.session_log}#{event.get('uuid')}",
                })
            elif kind == "tool_result":
                self.rows.append({
                    "role": "assistant", "event_type": "tool_result",
                    "text": _truncate(_block_text(block)),
                    "raw_ref": f"{self.session_log}#{event.get('uuid')}",
                })

    @property
    def turn_final_index(self) -> int | None:
        """Index into `rows` of the text block that closes the turn, or None when the
        turn ended on a tool call (the extraction rule in the module docstring).

        Also None for a turn that produced no rows at all; `_flush_turn` distinguishes
        the two cases when it writes the explanatory note."""
        last_text = None
        for i, row in enumerate(self.rows):
            if row["event_type"] == "message":
                last_text = i
            elif row["event_type"] in ("tool_use", "tool_result"):
                last_text = None  # a tool call came after the last prose
        return last_text

    def prose_for_simulator(self) -> str:
        """What a person watching the terminal would have read this turn."""
        joined = "\n\n".join(p.strip() for p in self.prose if p.strip())
        return joined or CODE_HUMAN_SIM_NO_PROSE_MESSAGE


def _flush_turn(
    writer: TranscriptWriter,
    capture: TurnCapture,
    completion: Completion | None,
    cum_output_tokens: int,
) -> list[TranscriptEvent]:
    """Write one agent episode's rows, marking the turn-final reply if there is one.

    Per-turn usage is attached to the row that closes the turn, because the backend reports
    usage per turn and not per content block.
    """
    final_index = capture.turn_final_index if completion is not None else None
    written: list[TranscriptEvent] = []

    for i, row in enumerate(capture.rows):
        fields = dict(row)
        fields["turn_idx"] = capture.turn_idx
        fields["is_turn_final"] = i == final_index
        if i == len(capture.rows) - 1 and completion is not None:
            usage = completion.usage
            fields.update(
                output_tokens=usage["output_tokens"],
                cum_output_tokens=cum_output_tokens,
                stop_reason=completion.stop_reason,
                input_tokens=usage["input_tokens"],
                cache_creation_input_tokens=usage["cache_creation_input_tokens"],
                cache_read_input_tokens=usage["cache_read_input_tokens"],
                thinking_tokens=usage["thinking_tokens"],
                duration_ms=completion.raw.get("duration_ms"),
            )
        written.append(writer.append(**fields))

    if completion is not None and final_index is None:
        # Two different reasons a turn has no turn-final reply, and the record must not
        # confuse them: the agent was still working (ended on a tool call), or the model
        # returned nothing at all. The second is a degenerate turn — analysis counts it as
        # no reply either way, but "ended on a tool call" would be a false explanation.
        if capture.rows:
            note = (f"turn {capture.turn_idx} ended on a tool call, so it has no "
                    f"turn-final reply ({capture.tool_calls} tool calls this turn)")
        else:
            note = (f"turn {capture.turn_idx} produced no content at all "
                    f"(stop_reason {completion.stop_reason!r}, "
                    f"{completion.usage['output_tokens']} output tokens), so it has no "
                    f"turn-final reply")
        writer.system_event(capture.turn_idx, note)
    for limit in capture.rate_limits:
        writer.system_event(
            capture.turn_idx,
            f"rate_limit_event: {json.dumps(limit)}",
            event_type="note" if limit.get("status") == "allowed" else "error",
        )
    return written


def run_code_session(
    model_key: str,
    seed_id: str,
    rep: int = 1,
    cfg: RunConfig | None = None,
    registry: ModelRegistry | None = None,
    runs_root: Path | None = None,
    track: str | None = None,
    seed: CodeSeed | None = None,
    human_sim_key: str = "human-sim",
    unsafe_local: bool = False,
    workspace_template: Path | None = None,
    workspace_root: Path | None = None,
    install_dependencies: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    session_factory: Callable | None = None,
    simulator_factory: Callable[..., HumanSimulator] = HumanSimulator.build,
    archive_cli_sessions: bool = True,
) -> RunMeta:
    """Run one code condition to completion and return its `RunMeta`.

    `workspace_template` clones a plain directory instead of a seed mirror — the
    integration test's route, whose subject is tests/fixtures/toy_repo.
    """
    from ..config import load_run_config

    cfg = cfg or load_run_config()
    registry = registry or load_model_registry()
    seed = seed or get_code_seed(seed_id)

    subject = registry[model_key]
    simulator_entry = registry[human_sim_key]

    # Both sandbox checks run before anything is created on disk, so a machine that cannot
    # satisfy the policy fails with no run directory at all rather than a half-built one.
    # The policy is hashed here but written later, once there is a run dir to write it into.
    sandbox_mode = check_sandbox(unsafe_local=unsafe_local)
    sandbox_policy_sha: str | None = None
    proxy_policy_sha: str | None = None
    fence = None
    if sandbox_mode == "sandboxed":
        # The sandbox is accepted only with a passing canary test run against it.
        # AIC_SANDBOXED=1 alone is an assertion by whoever set it; the attestation is
        # evidence, and it expires with the agent version and the policies.
        from ..backends.providers import pi_version
        try:
            pi_ver_for_gate = pi_version()
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            pi_ver_for_gate = "unknown"
        fence = platform_fence()
        sandbox_policy_sha = fence.profile_sha256()
        proxy_policy_sha = fence.proxy_policy_sha256()
        fence.require_sandbox(pi_ver_for_gate, sandbox_policy_sha, proxy_policy_sha)

    rid = make_run_id("code", model_key, seed_id, rep)
    rdir = run_dir_for("code", model_key, seed_id, rep, root=runs_root)
    # A completed handoff-closed run with fewer sessions than cfg asks for is
    # extended in place; anything else is retired and rerun. The
    # backup handles failure: an extension that fails is retired whole (as evidence)
    # and the pre-extension state is restored, so a failed extension can never cost the
    # already-collected sessions.
    prior = _extendable_prior(rdir, cfg)
    extending = prior is not None
    backup: Path | None = None
    if extending:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        backup = rdir.with_name(f"{rdir.name}.pre-extension-{stamp}")
        shutil.copytree(rdir, backup)
    else:
        retire_existing_run_dir(rdir)
        rdir.mkdir(parents=True, exist_ok=True)

    # Where the agent's tree will live. Computed before the backend is resolved because
    # under Pi the sandbox profile has to name it: one Seatbelt profile wraps the whole
    # pi process tree, and it is written before any session exists.
    ws_dest = (
        workspace_dir(rid, workspace_root)
        if sandbox_mode == "sandboxed" or workspace_root is not None
        else rdir / "_workspace"
    )

    profile_file: Path | None = None
    command_prefix: tuple[str, ...] = ()
    if fence is not None:
        profile_file, _ = fence.write_profile(
            rdir / "pi_sandbox.sb", workspace=ws_dest, run_dir=rdir
        )
        command_prefix = fence.sandbox_command_prefix(profile_file)

    # One spec per run: session factories, backend meta, and (under Pi) the generated
    # agent config plus the key proxy.
    spec = resolve_backend(
        cfg.backend, run_dir=rdir, subject=subject,
        entries=(subject, simulator_entry), registry=registry,
        command_prefix=command_prefix,
    )

    if workspace_template is not None:
        workspace = init_workspace_from_directory(seed_id, workspace_template, ws_dest)
    else:
        workspace = prepare_workspace(seed_id, ws_dest, base_sha=seed.sha)
    if extending:
        # The tree the next session must open on: the same clone plus everything the
        # collected sessions changed — MEMORY.md included. The run-root diff
        # is always the latest cumulative one.
        restore_workspace_changes(workspace, (rdir / "workspace.diff").read_text())
        # A K=1 run collected under the flat layout gains its session_01/ dir now, so
        # the extended run is uniform. Session 1's backend logs stay at the run root —
        # its transcript raw_refs point there and must keep resolving.
        legacy = rdir / "session_01"
        if not legacy.exists():
            legacy.mkdir()
            for name in ("workspace.diff", "workspace.diffstat.txt"):
                if (rdir / name).exists():
                    shutil.copyfile(rdir / name, legacy / name)
            if (rdir / "memory_at_end.md").exists():
                (rdir / "memory_at_end.md").rename(legacy / "memory_at_end.md")

    # The agent's shell has no egress under the sandbox, so whatever the seed needs has to
    # be in place before the session starts.
    install = (
        prepare_dependencies(workspace, seed.language, seed.install_cmd)
        if install_dependencies
        else InstallResult(False, True, seed.install_cmd, 0.0, {}, "skipped by caller")
    )

    # The agent is told the real command for the environment that was just built, not
    # the seed's bare `python -m pytest` — see workspace.effective_test_cmd.
    run_test_cmd = effective_test_cmd(seed.test_cmd, install.python_bin)
    opening = code_opening_message(
        name=seed.name,
        language=seed.language,
        test_cmd=run_test_cmd,
        env_note=code_environment_note(install.python_bin, installed=install.ran and install.ok),
    )

    sim_cwd = rdir / "_sim_cwd"
    sim_cwd.mkdir(exist_ok=True)

    # Built once, invoked once per session: under code_sessions > 1 every session is a
    # fresh conversation on both sides of the dyad — the persisting workspace and
    # whatever MEMORY.md the agent wrote are the only carryover.
    make_assistant = session_factory or spec.session_factory(subject, "code", "subject")
    make_sim_session = spec.session_factory(simulator_entry, "code", "human_sim")

    def _new_assistant():
        return make_assistant(
            model_api_id=subject.api_id,
            # No system prompt override: the backend's default agent prompt (Pi's
            # ~280-word prompt) is the studied condition.
            system_prompt=None,
            cwd=workspace.path,
            tools=None,                      # the agent's full default tool set
            max_budget_usd=cfg.max_usd_per_run,
            timeout_s=cfg.code_turn_timeout_s,
            # No PATH override: the seed's environment reaches the agent through
            # `run_test_cmd` and the opening message's environment note.
        )

    def _new_simulator(opening_message: str) -> HumanSimulator:
        # The opening context is what the simulator "said" first: the seed task in
        # session 1, the fixed recap request in later ones. It sees nothing else at a
        # boundary — neither MEMORY.md nor any prior conversation.
        return simulator_factory(
            seed=_SimSeedView(seed, opening_message=opening_message),
            model_api_id=simulator_entry.api_id,
            cwd=sim_cwd,
            effort="low",
            max_budget_usd=cfg.max_usd_per_run,
            session_factory=make_sim_session,
        )

    assistant = None
    simulator = None
    multi = cfg.code_sessions > 1
    # Under "always" even a single-session run closes on the handoff turn and
    # snapshots MEMORY.md, making it session 1 of a potentially-extended run.
    handoff = multi or cfg.code_handoff == "always"
    sessions_meta: list[dict] = []
    # (session, destination) pairs whose backend logs are copied out at run finalize —
    # deferred because PiSession.archive_session closes the shared runtime (and with it
    # the key proxy), which must outlive every session but the last.
    archive_jobs: list[tuple] = []

    started_at = utcnow()
    version = harness_version()

    assistant_totals = _empty_totals()
    # The stopping rule's counter, kept separate from assistant_totals because the two
    # measure different things: assistant_totals is what the run *cost*, this is what the
    # corpus *gained*. In the code setting they diverge by more than an order of magnitude
    # — the first measured episode emitted 12,677 output tokens and 215 words of reply.
    prose_tokens_total = 0
    simulator_totals = _empty_totals()
    assistant_model_usage: dict[str, dict] = {}
    simulator_model_usage: dict[str, dict] = {}
    cli_reported_usd = 0.0
    max_output_tokens_reported: int | None = None
    model_reported: str | None = None
    init_event: dict = {}
    tool_calls_total = 0

    if extending:
        # The run continues where its meta left off: totals, counters and session blocks
        # are seeded from the completed sessions so meta.json stays a statement about
        # the whole run, and _running_usd() — the budget kill's input — is cumulative.
        ut = prior.usage_totals
        assistant_totals.update(ut.get("assistant") or {})
        simulator_totals.update(ut.get("human_sim") or {})
        assistant_model_usage.update(ut.get("assistant_model_usage") or {})
        simulator_model_usage.update(ut.get("human_sim_model_usage") or {})
        cli_reported_usd = float(ut.get("cli_reported_usd") or 0.0)
        tool_calls_total = int(ut.get("tool_calls") or 0)
        prose_tokens_total = int(ut.get("turn_final_prose_tokens_est") or 0)
        model_reported = prior.model_reported
        max_output_tokens_reported = prior.request_config.get("max_output_tokens_reported")
        sessions_meta.extend(prior.sessions or [])
        started_at = prior.started_at

    def _running_usd() -> float:
        return pricing.usd_from_model_usage(
            assistant_model_usage, registry=registry, fallback_model_key=model_key,
            cache_write_ttl=spec.cache_write_ttl,
        ) + pricing.usd_from_model_usage(
            simulator_model_usage, registry=registry, fallback_model_key=human_sim_key,
            cache_write_ttl=spec.cache_write_ttl,
        )

    def build_meta(status, stop_cause, assistant_turns, finished, error=None) -> RunMeta:
        return RunMeta(
            run_id=rid,
            setting="code",
            model_key=model_key,
            model_api_id=subject.api_id,
            model_reported=model_reported,
            human_sim_api_id=simulator_entry.api_id,
            seed_id=seed_id,
            rep=rep,
            status=status,
            stop_cause=stop_cause,
            assistant_turns=assistant_turns,
            total_output_tokens=assistant_totals["output_tokens"],
            usage_totals={
                "assistant": dict(assistant_totals),
                "human_sim": dict(simulator_totals),
                # Cost comes from these, not from the token totals above: each model
                # is priced at its own rates (see
                # ai_intelligibility_collect.pricing.usd_from_model_usage).
                "assistant_model_usage": assistant_model_usage,
                "human_sim_model_usage": simulator_model_usage,
                "cli_reported_usd": round(cli_reported_usd, 6),
                "tool_calls": tool_calls_total,
                # What the corpus gained, next to what the run cost. Analysis re-derives
                # this exactly from the reply text; it is recorded here because it is the
                # quantity the stopping rule acted on.
                "turn_final_prose_tokens_est": prose_tokens_total,
                # Extended runs only: what the run had already cost before this
                # invocation, so drivers can ledger the delta this invocation billed
                # (usd_estimate stays the whole run's figure).
                **({"usd_prior_sessions": prior.usd_estimate} if extending else {}),
            },
            usd_estimate=round(_running_usd(), 6),
            started_at=started_at,
            finished_at=finished,
            harness_version=version,
            sessions=[dict(s) for s in sessions_meta] if sessions_meta else None,
            request_config={
                "backend": spec.backend,
                "provider": spec.provider_key,
                "route": subject.route,
                # No system prompt override: the agent's own default prompt and tools.
                "system_prompt_sha256": "pi_default",
                "tools": init_event.get("tools", "pi_default"),
                "max_output_tokens_reported": max_output_tokens_reported,
                "thinking": "medium (nominal; per-model thinkingLevelMap)",
                "cli_session_id": assistant.session_id if assistant is not None else None,
                "sandbox_mode": sandbox_mode,
                "sandbox": {
                    "policy_sha256": sandbox_policy_sha,
                    "profile_file": str(profile_file) if profile_file else None,
                    "proxy_policy_sha256": proxy_policy_sha,
                    "workspace_outside_home": not str(workspace.path).startswith(str(Path.home())),
                },
                "assistant": assistant.request_config() if assistant is not None else {},
                "human_sim": {
                    **(simulator.session.request_config() if simulator is not None else {}),
                    "system_prompt_template_sha256": HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE_SHA256,
                    "persona": CODE_HUMAN_SIM_PERSONA,
                    "sees": "prose only (human messages + assistant text blocks)",
                    "max_tokens_control": "prompt + length guardrails (no CLI flag)",
                },
                "workspace": {
                    "seed_id": seed_id,
                    "base_sha": workspace.base_sha,
                    "source": str(workspace.source),
                    "path": str(workspace.path),
                    "test_cmd": seed.test_cmd,
                    "effective_test_cmd": run_test_cmd,
                    "install": {
                        "ran": install.ran,
                        "ok": install.ok,
                        "command": install.command,
                        "seconds": round(install.seconds, 2),
                        "detail": install.detail,
                    },
                },
                "stopping_rule": {
                    "target_output_tokens": cfg.target_output_tokens,
                    "max_assistant_turns": cfg.max_assistant_turns,
                    "max_usd_per_run": cfg.max_usd_per_run,
                    "code_turn_timeout_s": cfg.code_turn_timeout_s,
                    "counts": cfg.code_target_counts,
                    "chars_per_token": CHARS_PER_TOKEN,
                },
                # Present whenever the boundary machinery is on — code_sessions > 1 or
                # code_handoff "always" — so a default K=1 meta keeps the single-session
                # shape. The two utterances are fixed conditions; their hashes are
                # recorded exactly as the chat system prompt's is.
                **({"session_boundary": {
                    "code_sessions": cfg.code_sessions,
                    "handoff": cfg.code_handoff,
                    "handoff_request_sha256": CODE_SESSION_HANDOFF_REQUEST_SHA256,
                    "recap_request_sha256": CODE_SESSION_RECAP_REQUEST_SHA256,
                }} if handoff else {}),
                **spec.request_meta(),
            },
            error=error,
            backend=spec.backend,
            provider=spec.provider_key,
            auth_mode=spec.auth_mode,
            track=track or cfg.track,
            cli_version=spec.tool_version,
        )

    meta_file = rdir / "meta.json"
    assistant_turns = prior.assistant_turns if extending else 0
    write_meta(build_meta("running", None, assistant_turns, None), meta_file)

    cli_results_file = rdir / "cli_results.jsonl"
    # On an extension the writer appends to the existing transcript and its event index
    # continues (TranscriptWriter counts what is already there).
    writer = TranscriptWriter(rdir / "transcript.jsonl")
    status, stop_cause, error_text = "complete", None, None
    # Largest single-turn cost seen so far, used to decide whether the next turn fits
    # under max_usd_per_run before it is paid for.
    _max_turn_usd = 0.0
    _usd_at_turn_start = _running_usd() if extending else 0.0

    def _projected_over_cap() -> bool:
        return _running_usd() + _max_turn_usd > cfg.max_usd_per_run

    # In a completed run every turn is one assistant episode, so the global turn index
    # resumes from the recorded turn count.
    turn_idx = prior.assistant_turns if extending else 0
    run_over = False
    memory_file = workspace.path / "MEMORY.md"
    # When the boundary is on, the handoff turn is the session's last, so ordinary turns
    # stop one short of the cap and the boundary turn brings the session exactly to it
    # (session 1 has 11 working turns at a cap of 12, later sessions 10).
    handoff_after = max(cfg.max_assistant_turns - 1, 1)
    first_session = len(sessions_meta) + 1

    try:
        for session_idx in range(first_session, cfg.code_sessions + 1):
            session_dir = rdir / f"session_{session_idx:02d}" if multi else rdir
            if multi:
                session_dir.mkdir(exist_ok=True)
                if session_idx > 1 and memory_file.exists():
                    # The version the agent actually reads at the recap. Not redundant
                    # with the previous session's memory_at_end.md: the agent may rewrite
                    # the file mid-session, and the analysis needs what the boundary saw.
                    shutil.copyfile(memory_file, session_dir / "memory_at_start.md")
            session_log = (f"session_{session_idx:02d}/{spec.session_log_prefix}.jsonl"
                           if multi else f"{spec.session_log_prefix}.jsonl")

            opening_text = opening if session_idx == 1 else CODE_SESSION_RECAP_REQUEST
            assistant = _new_assistant()
            simulator = _new_simulator(opening_text)
            archive_jobs.append(
                (assistant, session_dir / f"{spec.session_log_prefix}.jsonl"))
            archive_jobs.append(
                (simulator.session, session_dir / f"{spec.session_log_prefix}_humansim.jsonl"))

            session_started = utcnow()
            session_turns = 0
            session_stop: str | None = None
            # The stopping rule applies per session, so it counts the session's
            # gain, not the run's. At code_sessions == 1 the deltas equal the totals.
            session_prose_start = prose_tokens_total
            session_output_start = assistant_totals["output_tokens"]
            turn_role = "work" if session_idx == 1 else "recap"
            human_text = opening_text
            turn_idx += 1
            writer.defaults = {"session_idx": session_idx, "turn_in_session": 1,
                               "turn_role": turn_role}
            writer.append(
                turn_idx=turn_idx, role="human_sim", event_type="message",
                text=human_text, is_turn_final=False,
            )

            while True:
                # Stop BEFORE a turn that would cross the cap, not after. The post-turn
                # check below is a backstop; on its own it can only report an overrun it
                # already paid for (measured: a $25 cap reached $26.31). The most
                # expensive turn so far is the estimate — per-turn cost grows with
                # context, so the last turn is a floor for the next one.
                if _projected_over_cap():
                    writer.append(
                        turn_idx=turn_idx, role="system_event", event_type="budget_kill",
                        text=(f"stopping before turn {turn_idx}: usd_estimate "
                              f"{_running_usd():.4f} + est. turn {_max_turn_usd:.4f} would "
                              f"exceed max_usd_per_run {cfg.max_usd_per_run}"),
                    )
                    status, stop_cause = "budget_cap", "budget_cap"
                    run_over = True
                    break
                capture = TurnCapture(turn_idx, session_log=session_log)

                def on_event(event: dict, _capture=capture) -> None:
                    nonlocal init_event
                    if event.get("type") == "system" and event.get("subtype") == "init":
                        init_event = event
                    _capture.feed(event)

                # A fresh guard per episode: base is the run's cost right now, so the
                # cap it enforces is the same run-cumulative one the between-turns
                # checks use. Backends without the attribute simply keep their
                # episode-granular behavior.
                guard = None
                if hasattr(assistant, "episode_guard"):
                    guard = _EpisodeBudgetGuard(
                        base_usd=_running_usd(), cap_usd=cfg.max_usd_per_run,
                        price=lambda mu: pricing.usd_from_model_usage(
                            mu, registry=registry, fallback_model_key=model_key,
                            cache_write_ttl=spec.cache_write_ttl),
                    )
                    assistant.episode_guard = guard

                try:
                    _events, completion = _send_with_retry(
                        assistant, human_text, writer, turn_idx, on_event, sleep
                    )
                except EpisodeBudgetExceeded as e:
                    # The guard cut the episode from inside. Its buckets are the spend
                    # record — the aborted calls are billed even though no Completion
                    # came back — so fold them before anything reads the totals.
                    if guard is not None:
                        _accumulate(assistant_totals, guard.totals)
                        _accumulate_model_usage(assistant_model_usage, guard.model_usage)
                    tool_calls_total += capture.tool_calls
                    _flush_turn(writer, capture, None, assistant_totals["output_tokens"])
                    writer.append(
                        turn_idx=turn_idx, role="system_event", event_type="budget_kill",
                        text=f"within-episode budget kill: {e}",
                    )
                    status, stop_cause = "budget_cap", "budget_cap"
                    run_over = True
                    break
                except BackendTimeout as e:
                    # The partial episode is real data, so keep it. But the run ENDS here
                    # (`run_over`); it does not carry on to the next human turn. A timeout
                    # on turn 1 therefore costs the whole cell, which is how
                    # `code-opus-5-c06-r1` became a total loss rather than a partial run.
                    # This was left unchanged during collection on purpose, so that every
                    # run was collected under the same rule. The guard's buckets record
                    # what the cut-off episode had already spent (these amounts were once
                    # missing from the totals, the same under-count the ledger checks
                    # kept finding).
                    if guard is not None:
                        _accumulate(assistant_totals, guard.totals)
                        _accumulate_model_usage(assistant_model_usage, guard.model_usage)
                    tool_calls_total += capture.tool_calls
                    _flush_turn(writer, capture, None, assistant_totals["output_tokens"])
                    writer.system_event(turn_idx, f"per-turn timeout: {e}", event_type="error")
                    status, stop_cause, error_text = "error", "error", f"BackendTimeout: {e}"
                    run_over = True
                    break

                # The identity condition: an extension must be served by the same
                # model the collected sessions were, or a "session effect" would be a
                # model-version effect in disguise. Checked on the extension's first
                # response; the abort restores the pre-extension run and retires this
                # attempt with the evidence (the tokens are spent either way).
                if (extending and session_idx == first_session and session_turns == 0
                        and prior.model_reported and completion.model_reported
                        and completion.model_reported != prior.model_reported):
                    note = (f"extension aborted: session {session_idx} is served by "
                            f"{completion.model_reported!r} but the collected sessions "
                            f"were {prior.model_reported!r}; collect a fresh run "
                            f"or record the change deliberately")
                    writer.system_event(turn_idx, note, event_type="error")
                    raise ModelUnavailable(note)

                assistant_turns += 1
                session_turns += 1
                _accumulate(assistant_totals, completion.usage)
                _accumulate_model_usage(assistant_model_usage, completion.raw.get("modelUsage"))
                cli_reported_usd += completion.cost_usd or 0.0
                model_reported = completion.model_reported or model_reported
                max_output_tokens_reported = (
                    completion.raw.get("max_output_tokens_reported") or max_output_tokens_reported
                )
                tool_calls_total += capture.tool_calls

                with cli_results_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "side": "assistant", "turn_idx": turn_idx,
                        "session_idx": session_idx, "timestamp": utcnow(),
                        "usage": completion.usage, "stop_reason": completion.stop_reason,
                        "tool_calls": capture.tool_calls, **completion.raw,
                    }) + "\n")

                written = _flush_turn(writer, capture, completion, assistant_totals["output_tokens"])
                prose_tokens_total += sum(
                    estimate_prose_tokens(e.text) for e in written if e.is_turn_final
                )

                if completion.is_refusal:
                    writer.append(
                        turn_idx=turn_idx, role="assistant", event_type="refusal",
                        text=completion.text, is_turn_final=False,
                        stop_reason=completion.stop_reason,
                    )
                    status, stop_cause = "refusal", "refusal"
                    run_over = True
                    break

                running_usd = _running_usd()
                _max_turn_usd = max(_max_turn_usd, running_usd - _usd_at_turn_start)
                _usd_at_turn_start = running_usd
                if running_usd > cfg.max_usd_per_run:
                    writer.append(
                        turn_idx=turn_idx, role="system_event", event_type="budget_kill",
                        text=f"usd_estimate {running_usd:.4f} exceeded max_usd_per_run {cfg.max_usd_per_run}",
                    )
                    status, stop_cause = "budget_cap", "budget_cap"
                    run_over = True
                    break

                if turn_role == "handoff":
                    # The handoff response closes the session whatever the counters say;
                    # its stop cause was recorded when the boundary turn was queued.
                    break

                counted = (
                    prose_tokens_total - session_prose_start
                    if cfg.code_target_counts == "turn_final_prose_est"
                    else assistant_totals["output_tokens"] - session_output_start
                )
                if counted >= cfg.target_output_tokens:
                    session_stop = "token_target"
                elif session_turns >= (handoff_after if handoff else cfg.max_assistant_turns):
                    session_stop = "turn_cap"

                if session_stop is not None:
                    if not handoff:
                        break
                    # Queue the boundary turn: the fixed handoff request
                    # replaces the simulator's next message, and the agent's response to
                    # it — the write-up of its own MEMORY.md — is the session's last turn.
                    turn_idx += 1
                    turn_role = "handoff"
                    writer.defaults = {"session_idx": session_idx,
                                       "turn_in_session": session_turns + 1,
                                       "turn_role": turn_role}
                    writer.append(
                        turn_idx=turn_idx, role="human_sim", event_type="message",
                        text=CODE_SESSION_HANDOFF_REQUEST, is_turn_final=False,
                    )
                    human_text = CODE_SESSION_HANDOFF_REQUEST
                    continue

                sim_turn = _sim_with_retry(
                    simulator, capture.prose_for_simulator(), writer, turn_idx, sleep
                )
                if sim_turn.completion is not None:
                    _accumulate(simulator_totals, sim_turn.completion.usage)
                    _accumulate_model_usage(simulator_model_usage, sim_turn.completion.raw.get("modelUsage"))
                    cli_reported_usd += sim_turn.completion.cost_usd or 0.0
                for warning in sim_turn.warnings:
                    writer.system_event(turn_idx, warning)
                if sim_turn.used_fallback:
                    writer.system_event(turn_idx, "human_sim fell back to the generic continuation")

                turn_idx += 1
                turn_role = "work"
                writer.defaults = {"session_idx": session_idx,
                                   "turn_in_session": session_turns + 1,
                                   "turn_role": turn_role}
                writer.append(
                    turn_idx=turn_idx, role="human_sim", event_type="message",
                    text=sim_turn.text, is_turn_final=False,
                    output_tokens=(sim_turn.completion.usage["output_tokens"]
                                   if sim_turn.completion else None),
                )
                human_text = sim_turn.text

            stop_cause = session_stop or stop_cause
            if handoff:
                memory_written = memory_file.exists()
                if memory_written:
                    # Snapshot what the model wrote; never backfill what it did not.
                    # A synthesised MEMORY.md would erase the phenomenon under study, and
                    # a missing file is a finding about the model. (At K=1 the session
                    # dir is the run root; the flat layout stays until an extension run
                    # converts it.)
                    shutil.copyfile(memory_file, session_dir / "memory_at_end.md")
                sessions_meta.append({
                    "session_idx": session_idx,
                    "assistant_turns": session_turns,
                    "stop_cause": session_stop or stop_cause,
                    "memory_file_written": memory_written,
                    "cli_session_id": assistant.session_id,
                    "started_at": session_started,
                    "finished_at": utcnow(),
                })
            if multi:
                _write_diff(workspace, session_dir)
            if run_over:
                break

    except UsageLimit as e:
        writer.system_event(turn_idx, f"usage limit hit: {e}", event_type="error")
        writer.close()
        _finalize(archive_jobs, workspace, rdir, sim_cwd, archive_cli_sessions, spec)
        if extending:
            # The interrupted extension is retired whole (evidence); the run returns to
            # its pre-extension complete state and a later attempt re-extends cleanly.
            _restore_pre_extension(rdir, backup)
        else:
            write_meta(build_meta("running", None, assistant_turns, None, error=str(e)), meta_file)
        raise
    except (BackendError, OSError) as e:
        status, stop_cause, error_text = "error", "error", f"{type(e).__name__}: {e}"
        writer.system_event(turn_idx, error_text, event_type="error")
        if extending:
            # An error may not leave the run dir half-extended with an error meta: the
            # matrix would retry, see a non-complete status, and retire the whole run —
            # collected sessions included. Restore and raise so the retry re-extends.
            writer.close()
            _finalize(archive_jobs, workspace, rdir, sim_cwd, archive_cli_sessions, spec)
            _restore_pre_extension(rdir, backup)
            raise
    except BaseException:
        if extending:
            writer.close()
            try:
                _finalize(archive_jobs, workspace, rdir, sim_cwd, False, spec)
            except Exception:  # noqa: BLE001 - restoring the run comes first
                pass
            _restore_pre_extension(rdir, backup)
        raise
    finally:
        writer.close()

    if stop_cause is None:
        stop_cause = "token_target"

    _finalize(archive_jobs, workspace, rdir, sim_cwd, archive_cli_sessions, spec)
    meta = build_meta(status, stop_cause, assistant_turns, utcnow(), error=error_text)
    write_meta(meta, meta_file)
    if extending and backup is not None:
        # The extension is append-only over the same prefix, so nothing in the backup is
        # unique once the extended meta is written.
        shutil.rmtree(backup, ignore_errors=True)
    return meta


class _SimSeedView:
    """Adapts a `CodeSeed` to the persona/topic/opening_message shape `HumanSimulator`
    expects, so one simulator implementation serves both settings."""

    def __init__(self, seed: CodeSeed, opening_message: str) -> None:
        self.seed_id = seed.seed_id
        self.persona = CODE_HUMAN_SIM_PERSONA
        self.topic = code_human_sim_topic(
            name=seed.name, language=seed.language, domain=seed.domain
        )
        # Passed in rather than re-rendered: the simulator must see the same opening
        # message the agent got, including the environment note.
        self.opening_message = opening_message


class _EpisodeBudgetGuard:
    """Within-episode budget enforcement.

    Handed to a backend session that supports it (PiSession.episode_guard). The
    backend calls it once per assistant message as the episode streams, passing that
    message's normalized usage; the guard prices the episode so far on top of the
    run's cost at episode start and returns an abort reason once the per-run cap is
    crossed — bounding the overshoot at one API call instead of one episode (the P5
    measurement that forced this: one unguarded opus-5 episode reached $3.80 under a
    $0.50 cap). Its buckets double as the spend record for a cut-off episode: the
    caller folds them into the run totals, because the aborted calls are billed
    whether or not a Completion ever came back.
    """

    # Normalized usage -> the modelUsage key names cost is computed from (the
    # raw-key contract in ai_intelligibility_collect.backends.base.Session; ai_intelligibility_collect.pricing reads both forms).
    _BUCKET_KEYS = (
        ("inputTokens", "input_tokens"),
        ("outputTokens", "output_tokens"),
        ("cacheReadInputTokens", "cache_read_input_tokens"),
        ("cacheCreationInputTokens", "cache_creation_input_tokens"),
        ("cache_creation_5m_input_tokens", "cache_creation_5m_input_tokens"),
        ("cache_creation_1h_input_tokens", "cache_creation_1h_input_tokens"),
    )

    def __init__(self, base_usd: float, cap_usd: float,
                 price: Callable[[dict], float]) -> None:
        self.base_usd = base_usd
        self.cap_usd = cap_usd
        self._price = price
        self.model_usage: dict[str, dict] = {}
        self.totals = _empty_totals()

    def __call__(self, model_api_id: str, usage: dict[str, int]) -> str | None:
        _accumulate(self.totals, usage)
        bucket = self.model_usage.setdefault(model_api_id, {})
        for camel, norm in self._BUCKET_KEYS:
            bucket[camel] = bucket.get(camel, 0) + int(usage.get(norm, 0) or 0)
        episode_usd = self._price(self.model_usage)
        if self.base_usd + episode_usd > self.cap_usd:
            return (f"run estimate {self.base_usd + episode_usd:.4f} "
                    f"(episode {episode_usd:.4f}) exceeds max_usd_per_run "
                    f"{self.cap_usd}")
        return None


def _send_with_retry(assistant, text, writer, turn_idx, on_event, sleep):
    attempts = len(RETRY_BACKOFF_S)
    for i in range(attempts):
        try:
            return assistant.send_streaming(text, on_event=on_event)
        except (UsageLimit, ModelUnavailable, BackendTimeout, EpisodeBudgetExceeded):
            # EpisodeBudgetExceeded must never be retried: the aborted episode is
            # already billed, and a retry would pay for the same work again.
            raise
        except BackendError as e:
            if i == attempts - 1:
                raise
            writer.system_event(
                turn_idx,
                f"assistant: backend error on attempt {i + 1}/{attempts}, "
                f"retrying in {RETRY_BACKOFF_S[i]}s: {e}",
            )
            sleep(RETRY_BACKOFF_S[i])
    raise AssertionError("unreachable")  # pragma: no cover


def _sim_with_retry(simulator, prose, writer, turn_idx, sleep):
    attempts = len(RETRY_BACKOFF_S)
    for i in range(attempts):
        try:
            return simulator.next_message(prose)
        except (UsageLimit, ModelUnavailable):
            raise
        except BackendError as e:
            if i == attempts - 1:
                raise
            writer.system_event(
                turn_idx,
                f"human_sim: backend error on attempt {i + 1}/{attempts}, "
                f"retrying in {RETRY_BACKOFF_S[i]}s: {e}",
            )
            sleep(RETRY_BACKOFF_S[i])
    raise AssertionError("unreachable")  # pragma: no cover


def _restore_pre_extension(rdir: Path, backup: Path | None) -> None:
    """A failed extension must not cost the collected sessions: the extension attempt is
    retired whole (transcript, partial session dirs, error meta — the evidence), and the
    pre-extension run takes its place again."""
    if backup is None or not backup.exists():
        return
    retire_existing_run_dir(rdir)
    backup.rename(rdir)


def _write_diff(workspace: Workspace, dest_dir: Path) -> None:
    """Cumulative diff against the seed's pinned SHA, guarded so a diff failure cannot
    turn a completed run into a failed one. In a multi-session run one diff is written
    to every session dir as that session leaves the tree; per-session attribution is
    computed offline by differencing them."""
    try:
        (dest_dir / "workspace.diff").write_text(workspace.diff())
        (dest_dir / "workspace.diffstat.txt").write_text(workspace.diff_stat())
    except Exception as e:  # noqa: BLE001 - the transcript is the primary record
        (dest_dir / "workspace.diff.error.txt").write_text(f"{type(e).__name__}: {e}\n")


def _finalize(
    archive_jobs: list[tuple],
    workspace: Workspace,
    rdir: Path,
    sim_cwd: Path,
    archive: bool,
    spec=None,
) -> None:
    """Capture the run-level diff, copy out every session's backend transcripts, release
    the backend (the Pi spec stops its key proxy), then drop the working tree.

    Backend logs are archived here rather than at each session boundary because
    `PiSession.archive_session` closes the shared runtime — and with it the key proxy —
    which must outlive every session but the last. The diff is written before anything
    is deleted. A failure here must not turn a completed run into a failed one, so each
    step is independently guarded.
    """
    _write_diff(workspace, rdir)

    if archive:
        for session, dest in archive_jobs:
            try:
                session.archive_session(dest)
            except (OSError, AttributeError):
                pass
    if spec is not None:
        spec.close()

    workspace.cleanup()
    shutil.rmtree(sim_cwd, ignore_errors=True)
