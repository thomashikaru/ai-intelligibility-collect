"""Essay-setting run: one PERSUADE assignment, one reply.

No simulator, no follow-up turn and no tools: the model gets the assignment text verbatim
as a single user message under the identity-line system prompt, and the run ends after
its reply (`stop_cause = "single_reply"`). Everything else — backend resolution, thinking
level, max output tokens, retries, refusal handling, the transcript and meta.json
shapes — is the chat setting's, so the two settings differ only in what the model is
asked.

The assignment is recorded as the turn-1 `human_sim` event, as the chat seed's opening
message is: in both settings it is fixed text that no simulator call produced.
"""
from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from .. import pricing
from ..backends.base import BackendError, Completion, UsageLimit
from ..backends.providers import resolve_backend
from ..config import ModelRegistry, RunConfig, load_model_registry
from ..schema import RunMeta
from ..schema import run_dir as run_dir_for
from ..schema import run_id as make_run_id
from ..seeds import EssaySeed, get_essay_seed
from .chat import _accumulate, _accumulate_model_usage, _call_with_retry, _empty_totals
from .prompts import (
    ESSAY_ASSISTANT_SYSTEM_PROMPT_TEMPLATE_SHA256,
    essay_assistant_system_prompt,
    sha256_text,
)
from .transcript import (
    TranscriptWriter,
    harness_version,
    retire_existing_run_dir,
    utcnow,
    write_meta,
)


def run_essay_session(
    model_key: str,
    seed_id: str,
    rep: int = 1,
    cfg: RunConfig | None = None,
    registry: ModelRegistry | None = None,
    runs_root: Path | None = None,
    track: str | None = None,
    seed: EssaySeed | None = None,
    sleep: Callable[[float], None] = time.sleep,
    session_factory: Callable | None = None,
    archive_cli_sessions: bool = True,
) -> RunMeta:
    """Collect one essay and return its `RunMeta`.

    Raises `UsageLimit` after flushing the transcript and leaving `meta.status ==
    "running"`, exactly as the chat setting does, so the orchestrator re-runs the cell.
    """
    from ..config import load_run_config

    cfg = cfg or load_run_config()
    registry = registry or load_model_registry()
    seed = seed or get_essay_seed(seed_id)
    if seed.seed_id != seed_id:
        raise ValueError(f"seed {seed.seed_id!r} passed for seed_id {seed_id!r}")

    subject = registry[model_key]
    rid = make_run_id("essay", model_key, seed_id, rep)
    rdir = run_dir_for("essay", model_key, seed_id, rep, root=runs_root)
    retire_existing_run_dir(rdir)
    rdir.mkdir(parents=True, exist_ok=True)
    session_cwd = rdir / "_session_cwd"
    session_cwd.mkdir(exist_ok=True)

    spec = resolve_backend(cfg.backend, run_dir=rdir, subject=subject,
                           entries=(subject,), registry=registry)
    system_prompt = essay_assistant_system_prompt(spec.assistant_name, spec.vendor_name)
    system_prompt_sha = sha256_text(system_prompt)

    assistant = (session_factory or spec.session_factory(subject, "essay", "subject"))(
        model_api_id=subject.api_id,
        system_prompt=system_prompt,
        cwd=session_cwd,
        tools="",
        max_budget_usd=cfg.max_usd_per_run,
    )

    started_at = utcnow()
    version = harness_version()
    totals = _empty_totals()
    model_usage: dict[str, dict] = {}
    cli_reported_usd = 0.0
    max_output_tokens_reported: int | None = None
    model_reported: str | None = None

    def build_meta(status: str, stop_cause: str | None, turns: int, finished: str | None,
                   error: str | None = None) -> RunMeta:
        return RunMeta(
            run_id=rid,
            setting="essay",
            model_key=model_key,
            model_api_id=subject.api_id,
            model_reported=model_reported,
            human_sim_api_id=None,
            seed_id=seed_id,
            rep=rep,
            status=status,
            stop_cause=stop_cause,
            assistant_turns=turns,
            total_output_tokens=totals["output_tokens"],
            usage_totals={
                "assistant": dict(totals),
                "assistant_model_usage": model_usage,
                "cli_reported_usd": round(cli_reported_usd, 6),
            },
            usd_estimate=round(pricing.usd_from_model_usage(
                model_usage, registry=registry, fallback_model_key=model_key,
                cache_write_ttl=spec.cache_write_ttl), 6),
            started_at=started_at,
            finished_at=finished,
            harness_version=version,
            request_config={
                "backend": spec.backend,
                "provider": spec.provider_key,
                "route": subject.route,
                "system_prompt_sha256": system_prompt_sha,
                "system_prompt_template_sha256": ESSAY_ASSISTANT_SYSTEM_PROMPT_TEMPLATE_SHA256,
                "tools": "none",
                "max_output_tokens_reported": max_output_tokens_reported,
                "thinking": getattr(spec, "thinking_label",
                                    "medium (nominal; per-model thinkingLevelMap)"),
                "cli_session_id": assistant.session_id,
                "assistant": assistant.request_config(),
                "essay": {
                    "prompt_name": seed.prompt_name,
                    "assignment_sha256": seed.assignment_sha256,
                    "user_message": "assignment verbatim, nothing added",
                },
                "stopping_rule": {"single_reply": True,
                                  "max_usd_per_run": cfg.max_usd_per_run},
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

    writer = TranscriptWriter(rdir / "transcript.jsonl")
    status, stop_cause, error_text, turns = "complete", "single_reply", None, 0

    try:
        writer.append(turn_idx=1, role="human_sim", event_type="message",
                      text=seed.assignment, is_turn_final=False)
        completion: Completion = _call_with_retry(
            assistant.send, seed.assignment, writer, 1, "assistant", sleep=sleep)
        turns = 1
        _accumulate(totals, completion.usage)
        _accumulate_model_usage(model_usage, completion.raw.get("modelUsage"))
        cli_reported_usd += completion.cost_usd or 0.0
        model_reported = completion.model_reported
        max_output_tokens_reported = completion.raw.get("max_output_tokens_reported")
        with (rdir / "cli_results.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "side": "assistant", "turn_idx": 1, "timestamp": utcnow(),
                "usage": completion.usage, "stop_reason": completion.stop_reason,
                **completion.raw,
            }) + "\n")

        writer.append(
            turn_idx=1, role="assistant",
            event_type="refusal" if completion.is_refusal else "message",
            text=completion.text,
            is_turn_final=not completion.is_refusal,
            output_tokens=completion.usage["output_tokens"],
            cum_output_tokens=totals["output_tokens"],
            stop_reason=completion.stop_reason,
            input_tokens=completion.usage["input_tokens"],
            cache_creation_input_tokens=completion.usage["cache_creation_input_tokens"],
            cache_read_input_tokens=completion.usage["cache_read_input_tokens"],
            thinking_tokens=completion.usage["thinking_tokens"],
            duration_ms=completion.raw.get("duration_ms"),
            raw_ref=f"{spec.session_log_prefix}_assistant.jsonl#{completion.raw.get('uuid')}",
        )
        if completion.is_refusal:
            status, stop_cause = "refusal", "refusal"
        elif completion.is_truncated:
            # A cut-off essay is a collection defect to report. The text is kept and the
            # run stays complete; the analysis finds truncated essays by this note.
            writer.system_event(1, "COLLECTION DEFECT: essay truncated at max_tokens")
    except UsageLimit as e:
        writer.system_event(1, f"usage limit hit: {e}", event_type="error")
        writer.close()
        _finalize(assistant, rdir, session_cwd, archive_cli_sessions, spec)
        write_meta(build_meta("running", None, turns, None, error=str(e)), meta_file)
        raise
    except (BackendError, OSError) as e:
        status, stop_cause, error_text = "error", "error", f"{type(e).__name__}: {e}"
        writer.system_event(1, error_text, event_type="error")
    finally:
        writer.close()

    _finalize(assistant, rdir, session_cwd, archive_cli_sessions, spec)
    meta = build_meta(status, stop_cause, turns, utcnow(), error=error_text)
    write_meta(meta, meta_file)
    return meta


def _finalize(assistant, rdir: Path, session_cwd: Path, archive: bool, spec) -> None:
    """Archive the backend transcript as provenance, release the backend, drop the scratch
    cwd. A failure here never turns a finished run into a failed one (as in the chat
    setting)."""
    if archive:
        try:
            assistant.archive_session(rdir / f"{spec.session_log_prefix}_assistant.jsonl")
        except (OSError, AttributeError):
            pass
    spec.close()
    try:
        shutil.rmtree(session_cwd)
    except OSError:
        pass
