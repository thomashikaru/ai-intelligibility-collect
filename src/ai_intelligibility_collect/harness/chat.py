"""Chat-setting run: a human simulator and a subject model talking until the stopping
rule fires.

Both sides are tool-less backend sessions, so role
transposition is structural rather than something the loop has to get right: each side
holds its own view and the loop only shuttles text between them.

Turn accounting: `turn_idx` counts human/assistant
exchanges starting at 1, the seed opening message is turn 1's human event and costs no
simulator call, and every assistant reply in this setting is turn-final (with `--tools ""`
a call is exactly one assistant turn and no `tool_use` can follow the text).
"""
from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from .. import pricing
from ..backends.base import (
    BackendError,
    Completion,
    ModelUnavailable,
    UsageLimit,
)
from ..backends.providers import resolve_backend
from ..config import ModelRegistry, RunConfig, load_model_registry
from ..schema import RunMeta
from ..schema import run_dir as run_dir_for
from ..schema import run_id as make_run_id
from ..seeds import ChatSeed, get_chat_seed
from .human_sim import HumanSimulator
from .prompts import (
    HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE_SHA256,
    chat_assistant_system_prompt,
    sha256_text,
)
from .transcript import (
    TranscriptWriter,
    harness_version,
    retire_existing_run_dir,
    utcnow,
    write_meta,
)

RETRY_BACKOFF_S = (5, 20, 60)
MAX_TRUNCATIONS_LOGGED = 3

# Accumulated into meta.usage_totals. The per-TTL cache-creation split is carried here
# (not per event) because it only affects costing, which is computed from run totals.
TOKEN_KINDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_creation_5m_input_tokens",
    "cache_creation_1h_input_tokens",
    "cache_read_input_tokens",
    "thinking_tokens",
)


def _empty_totals() -> dict[str, int]:
    return {kind: 0 for kind in TOKEN_KINDS}


def _accumulate(totals: dict[str, int], usage: dict[str, int]) -> None:
    for kind in TOKEN_KINDS:
        totals[kind] += int(usage.get(kind, 0) or 0)


def _accumulate_model_usage(totals: dict[str, dict], model_usage: dict) -> None:
    """Sum the backend's per-model usage (`modelUsage`) across turns.

    This is what cost is computed from, each model priced at its own rates (see
    ai_intelligibility_collect.pricing.usd_from_model_usage).
    """
    for api_id, usage in (model_usage or {}).items():
        bucket = totals.setdefault(api_id, {})
        for field, value in usage.items():
            if isinstance(value, (int, float)):
                bucket[field] = bucket.get(field, 0) + value


def _call_with_retry(
    send: Callable[[str], Completion],
    text: str,
    writer: TranscriptWriter,
    turn_idx: int,
    label: str,
    sleep: Callable[[float], None] = time.sleep,
) -> Completion:
    """Retry transient backend failures; never retry a usage limit or a dead model.

    A `UsageLimit` means the window is exhausted, so retrying would only use up the run's
    remaining time. It propagates to the orchestrator (`harness.runner`), which makes the
    pause/resume decision. `ModelUnavailable` is a configuration error.
    """
    attempts = len(RETRY_BACKOFF_S)
    for i in range(attempts):
        try:
            return send(text)
        except (UsageLimit, ModelUnavailable):
            raise
        except BackendError as e:
            if i == attempts - 1:
                raise
            writer.system_event(
                turn_idx,
                f"{label}: backend error on attempt {i + 1}/{attempts}, "
                f"retrying in {RETRY_BACKOFF_S[i]}s: {e}",
            )
            sleep(RETRY_BACKOFF_S[i])
    raise AssertionError("unreachable")  # pragma: no cover


def run_chat_session(
    model_key: str,
    seed_id: str,
    rep: int = 1,
    cfg: RunConfig | None = None,
    registry: ModelRegistry | None = None,
    runs_root: Path | None = None,
    track: str | None = None,
    seed: ChatSeed | None = None,
    human_sim_key: str = "human-sim",
    sleep: Callable[[float], None] = time.sleep,
    session_factory: Callable | None = None,
    simulator_factory: Callable[..., HumanSimulator] = HumanSimulator.build,
    archive_cli_sessions: bool = True,
) -> RunMeta:
    """Run one chat condition to completion and return its `RunMeta`.

    Raises `UsageLimit` after flushing the transcript and leaving `meta.status ==
    "running"`, so the orchestrator can tell an exhausted window apart from a finished
    run and rerun the condition later.
    """
    from ..config import load_run_config

    cfg = cfg or load_run_config()
    registry = registry or load_model_registry()
    seed = seed or get_chat_seed(seed_id)

    subject = registry[model_key]
    simulator_entry = registry[human_sim_key]

    rid = make_run_id("chat", model_key, seed_id, rep)
    rdir = run_dir_for("chat", model_key, seed_id, rep, root=runs_root)
    retire_existing_run_dir(rdir)
    rdir.mkdir(parents=True, exist_ok=True)
    session_cwd = rdir / "_session_cwd"
    session_cwd.mkdir(exist_ok=True)

    # One spec per run: session factories, backend meta, and (under Pi) the generated
    # agent config plus the key proxy.
    spec = resolve_backend(
        cfg.backend, run_dir=rdir, subject=subject,
        entries=(subject, simulator_entry), registry=registry,
    )
    system_prompt = chat_assistant_system_prompt(spec.assistant_name, spec.vendor_name)
    system_prompt_sha = sha256_text(system_prompt)

    assistant = (session_factory or spec.session_factory(subject, "chat", "subject"))(
        model_api_id=subject.api_id,
        system_prompt=system_prompt,
        cwd=session_cwd,
        tools="",
        max_budget_usd=cfg.max_usd_per_run,
    )
    simulator = simulator_factory(
        seed=seed,
        model_api_id=simulator_entry.api_id,
        cwd=session_cwd,
        effort="low",
        max_budget_usd=cfg.max_usd_per_run,
        session_factory=spec.session_factory(simulator_entry, "chat", "human_sim"),
    )

    started_at = utcnow()
    version = harness_version()

    assistant_totals = _empty_totals()
    simulator_totals = _empty_totals()
    assistant_model_usage: dict[str, dict] = {}
    simulator_model_usage: dict[str, dict] = {}
    cli_reported_usd = 0.0
    max_output_tokens_reported: int | None = None
    model_reported: str | None = None
    truncations = 0

    def _running_usd() -> float:
        return pricing.usd_from_model_usage(
            assistant_model_usage, registry=registry, fallback_model_key=model_key,
            cache_write_ttl=spec.cache_write_ttl,
        ) + pricing.usd_from_model_usage(
            simulator_model_usage, registry=registry, fallback_model_key=human_sim_key,
            cache_write_ttl=spec.cache_write_ttl,
        )

    def build_meta(
        status: str,
        stop_cause: str | None,
        assistant_turns: int,
        finished: str | None,
        error: str | None = None,
    ) -> RunMeta:
        return RunMeta(
            run_id=rid,
            setting="chat",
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
                # The backend's own list-price estimate, summed over calls. Kept beside
                # our independent ai_intelligibility_collect.pricing figure as a
                # cross-check.
                # Priced from these, not from the token totals above (see
                # ai_intelligibility_collect.pricing.usd_from_model_usage).
                "assistant_model_usage": assistant_model_usage,
                "human_sim_model_usage": simulator_model_usage,
                "cli_reported_usd": round(cli_reported_usd, 6),
            },
            usd_estimate=round(_running_usd(), 6),
            started_at=started_at,
            finished_at=finished,
            harness_version=version,
            request_config={
                "backend": spec.backend,
                "provider": spec.provider_key,
                "route": subject.route,
                # Required top-level keys; they describe the assistant side, which is
                # the studied condition.
                "system_prompt_sha256": system_prompt_sha,
                "tools": "none",
                "max_output_tokens_reported": max_output_tokens_reported,
                "thinking": getattr(spec, "thinking_label",
                                    "medium (nominal; per-model thinkingLevelMap)"),
                "cli_session_id": assistant.session_id,
                "assistant": assistant.request_config(),
                "human_sim": {
                    **simulator.session.request_config(),
                    "system_prompt_template_sha256": HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE_SHA256,
                    "persona": seed.persona,
                    "topic": seed.topic,
                    # The roadmap's max_tokens=500 has no backend equivalent; the length
                    # cap lives in the prompt and in human_sim.py's guardrails.
                    "max_tokens_control": "prompt + length guardrails (no CLI flag)",
                    "thinking": "off",
                },
                "stopping_rule": {
                    "target_output_tokens": cfg.target_output_tokens_for("chat"),
                    "max_assistant_turns": cfg.max_assistant_turns,
                    "max_usd_per_run": cfg.max_usd_per_run,
                },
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
    write_meta(build_meta("running", None, 0, None), meta_file)

    cli_results_file = rdir / "cli_results.jsonl"
    writer = TranscriptWriter(rdir / "transcript.jsonl")
    status = "complete"
    stop_cause: str | None = None
    error_text: str | None = None
    assistant_turns = 0
    # Largest single-turn cost seen so far, used to decide whether the next turn fits
    # under max_usd_per_run before it is paid for.
    _max_turn_usd = 0.0
    _usd_at_turn_start = 0.0

    def _projected_over_cap() -> bool:
        return _running_usd() + _max_turn_usd > cfg.max_usd_per_run

    turn_idx = 1

    def record_raw(side: str, turn: int, completion: Completion) -> None:
        """Full backend result metadata per call, for the cost ledger. It cannot live in
        TranscriptEvent (modelUsage folds in auxiliary calls and is not per-event token
        truth), so it sits beside the transcript instead of inside it."""
        with cli_results_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "side": side, "turn_idx": turn, "timestamp": utcnow(),
                "usage": completion.usage, "stop_reason": completion.stop_reason,
                **completion.raw,
            }) + "\n")

    try:
        writer.append(
            turn_idx=turn_idx, role="human_sim", event_type="message",
            text=seed.opening_message, is_turn_final=False,
        )
        human_text = seed.opening_message

        while True:
            # Stop BEFORE a turn that would cross the cap, not after. The post-turn check
            # below is a backstop; on its own it can only report an overrun it already
            # paid for (measured: a $25 cap reached $26.31). The most expensive turn so
            # far is the estimate — per-turn cost grows with context, so the last turn is
            # a floor for the next one.
            if _projected_over_cap():
                writer.append(
                    turn_idx=turn_idx, role="system_event", event_type="budget_kill",
                    text=(f"stopping before turn {turn_idx}: usd_estimate "
                          f"{_running_usd():.4f} + est. turn {_max_turn_usd:.4f} would "
                          f"exceed max_usd_per_run {cfg.max_usd_per_run}"),
                )
                status, stop_cause = "budget_cap", "budget_cap"
                break
            completion = _call_with_retry(
                assistant.send, human_text, writer, turn_idx, "assistant", sleep=sleep
            )
            assistant_turns += 1
            _accumulate(assistant_totals, completion.usage)
            _accumulate_model_usage(assistant_model_usage, completion.raw.get("modelUsage"))
            cli_reported_usd += completion.cost_usd or 0.0
            model_reported = completion.model_reported or model_reported
            max_output_tokens_reported = (
                completion.raw.get("max_output_tokens_reported") or max_output_tokens_reported
            )
            record_raw("assistant", turn_idx, completion)

            is_refusal = completion.is_refusal
            writer.append(
                turn_idx=turn_idx,
                role="assistant",
                event_type="refusal" if is_refusal else "message",
                text=completion.text,
                # A refusal is not the language this study is about, so it is kept out
                # of the text extracted for analysis rather than counted as a normal reply.
                is_turn_final=not is_refusal,
                output_tokens=completion.usage["output_tokens"],
                cum_output_tokens=assistant_totals["output_tokens"],
                stop_reason=completion.stop_reason,
                input_tokens=completion.usage["input_tokens"],
                cache_creation_input_tokens=completion.usage["cache_creation_input_tokens"],
                cache_read_input_tokens=completion.usage["cache_read_input_tokens"],
                thinking_tokens=completion.usage["thinking_tokens"],
                duration_ms=completion.raw.get("duration_ms"),
                raw_ref=f"{spec.session_log_prefix}_assistant.jsonl#{completion.raw.get('uuid')}",
            )

            if is_refusal:
                status, stop_cause = "refusal", "refusal"
                break

            if completion.is_truncated:
                truncations += 1
                if truncations <= MAX_TRUNCATIONS_LOGGED:
                    # Truncation is data about the model, not a harness failure: the
                    # partial text is kept and the run continues.
                    writer.system_event(
                        turn_idx,
                        f"assistant reply truncated at max_tokens "
                        f"(truncation {truncations} in this run)",
                    )

            running_usd = _running_usd()
            _max_turn_usd = max(_max_turn_usd, running_usd - _usd_at_turn_start)
            _usd_at_turn_start = running_usd
            if running_usd > cfg.max_usd_per_run:
                writer.append(
                    turn_idx=turn_idx, role="system_event", event_type="budget_kill",
                    text=f"usd_estimate {running_usd:.4f} exceeded max_usd_per_run {cfg.max_usd_per_run}",
                )
                status, stop_cause = "budget_cap", "budget_cap"
                break

            if assistant_totals["output_tokens"] >= cfg.target_output_tokens_for("chat"):
                stop_cause = "token_target"
                break
            if assistant_turns >= cfg.max_assistant_turns:
                stop_cause = "turn_cap"
                break

            sim_turn = _call_sim_with_retry(simulator, completion.text, writer, turn_idx, sleep)
            if sim_turn.completion is not None:
                _accumulate(simulator_totals, sim_turn.completion.usage)
                _accumulate_model_usage(simulator_model_usage, sim_turn.completion.raw.get("modelUsage"))
                cli_reported_usd += sim_turn.completion.cost_usd or 0.0
                record_raw("human_sim", turn_idx + 1, sim_turn.completion)
            for warning in sim_turn.warnings:
                writer.system_event(turn_idx, warning)
            if sim_turn.used_fallback:
                writer.system_event(
                    turn_idx, "human_sim fell back to the generic continuation message"
                )

            turn_idx += 1
            writer.append(
                turn_idx=turn_idx, role="human_sim", event_type="message",
                text=sim_turn.text, is_turn_final=False,
                output_tokens=(sim_turn.completion.usage["output_tokens"]
                               if sim_turn.completion else None),
                stop_reason=(sim_turn.completion.stop_reason if sim_turn.completion else None),
                raw_ref=f"{spec.session_log_prefix}_humansim.jsonl#{sim_turn.completion.raw.get('uuid')}"
                        if sim_turn.completion else None,
            )
            human_text = sim_turn.text

    except UsageLimit as e:
        # Leave status "running": the window, not the run, is what ended. The
        # orchestrator reruns the condition, which retires this directory.
        writer.system_event(turn_idx, f"usage limit hit: {e}", event_type="error")
        writer.close()
        _finalize_sessions(assistant, simulator, rdir, session_cwd,
                           archive_cli_sessions, spec)
        write_meta(build_meta("running", None, assistant_turns, None, error=str(e)), meta_file)
        raise
    except (BackendError, OSError) as e:
        status, stop_cause, error_text = "error", "error", f"{type(e).__name__}: {e}"
        writer.system_event(turn_idx, error_text, event_type="error")
    finally:
        writer.close()

    if stop_cause is None:
        stop_cause = "token_target"

    _finalize_sessions(assistant, simulator, rdir, session_cwd, archive_cli_sessions, spec)
    meta = build_meta(status, stop_cause, assistant_turns, utcnow(), error=error_text)
    write_meta(meta, meta_file)
    return meta


def _call_sim_with_retry(simulator, assistant_text, writer, turn_idx, sleep):
    """The simulator's own guardrails handle bad *content*; this handles bad *calls*."""
    attempts = len(RETRY_BACKOFF_S)
    for i in range(attempts):
        try:
            return simulator.next_message(assistant_text)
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


def _finalize_sessions(
    assistant,
    simulator: HumanSimulator,
    rdir: Path,
    session_cwd: Path,
    archive: bool,
    spec=None,
) -> None:
    """Pull both persisted backend transcripts into the run dir as provenance, release
    the backend (the Pi spec stops its key proxy), then drop the scratch cwd. A failure
    while archiving must never turn a completed run into a failed one, so failures are
    ignored: the transcript and meta.json are the primary record."""
    prefix = spec.session_log_prefix if spec is not None else "cli_session"
    if archive:
        for session, name in (
            (assistant, f"{prefix}_assistant.jsonl"),
            (simulator.session, f"{prefix}_humansim.jsonl"),
        ):
            try:
                session.archive_session(rdir / name)
            except (OSError, AttributeError):
                pass
    if spec is not None:
        spec.close()
    try:
        shutil.rmtree(session_cwd)
    except OSError:
        pass
