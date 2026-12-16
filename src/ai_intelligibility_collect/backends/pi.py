"""Pi backend (`pi --mode json -p`) — one subprocess per conversational turn.

The one agent backend for both settings and every vendor. A `PiSession` owns one Pi
session: it allocates a UUID and passes
`--session-id`/`--session-dir` on every call — Pi creates the session on the first call
and appends turns on later ones (verified in the 2026-09-01 LM Studio probe). Every call
repeats the full flag set; the config isolation flags (`--no-extensions --no-skills
--no-prompt-templates --no-themes --no-context-files --no-approve`) plus a run-local
`PI_CODING_AGENT_DIR` keep your own ~/.pi setup out of the condition.

Two measured traps this module encodes:

* **stdin must be redirected.** Without it, `-p` blocks on the open pipe (measured:
  150 s hang, zero output). The prompt goes as an argument after `--`; only a prompt
  too large for argv (> ~200 kB) uses the stdin pipe, which print mode merges into the
  prompt.
* **The event stream carries no session-entry ids.** Transcript `raw_ref`s must point
  into the archived session file, so after each subprocess exits the session file is
  read and adapted events get their entry ids by aligning (role, timestamp) in order.
  This is why `send_streaming` replays events to `on_event` after the turn rather than
  live — nothing in the harness consumes them mid-turn, and the ids are unknowable
  until the file is on disk.

Usage normalization: `thinking_tokens := usage.reasoning` (a subset of output),
`cache_read := cacheRead`, `cache_creation := cacheWrite`, with Pi's Anthropic-only
`cacheWrite1h` carried through as the per-TTL split ai_intelligibility_collect.pricing prices from. On the
Bedrock Converse route the field is simply never populated — Converse reports input,
output, cacheRead and cacheWrite but no reasoning count — so `thinking_tokens` is 0 for
every model served over Converse, which is a property of the route and not a
measurement.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid as uuid_mod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .base import (
    BackendError,
    BackendTimeout,
    Completion,
    EpisodeBudgetExceeded,
    ModelUnavailable,
    UsageLimit,
)

DEFAULT_TIMEOUT_S = 900

# Prompts above this go over stdin (print mode merges piped stdin into the prompt);
# below it, an argument after `--` keeps stdin safely at /dev/null.
ARGV_PROMPT_LIMIT = 200_000

THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")

# Passed on every call, alongside a run-local PI_CODING_AGENT_DIR. This is what keeps
# your own ~/.pi (installed packages, a custom models.json, a global AGENTS.md) out of
# the condition. `--no-context-files` also matters in the code setting: seed repo c01
# includes a CLAUDE.md that Pi would otherwise read. Chat isolation under Pi is this
# list, recorded per run in meta.
ISOLATION_FLAGS = (
    "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-themes",
    "--no-context-files", "--no-approve",
)

# Classification hints for Pi/vendor error text. HTTP-level phrasing varies per vendor;
# these were confirmed per dialect in short test runs.
USAGE_LIMIT_HINTS = (
    "rate limit", "rate_limit", "429", "quota", "overloaded", "insufficient balance",
    "insufficient credit", "out of credits", "billing", "402",
)
MISSING_MODEL_HINTS = (
    "model not found", "model_not_found", "no such model", "does not exist",
    "unknown model", "404", "not_found_error", "may not exist",
    # Bedrock's wording for an id the account cannot invoke.
    "model identifier is invalid",
)

# Bedrock. Both per-minute request/token
# exhaustion and daily token exhaustion arrive as `ThrottlingException`, which pi-ai
# prefixes "Throttling error:", and Bedrock sends no Retry-After — so the harness sets
# the wait. A per-minute window reopens within the minute; a daily quota does not, so it
# is left without a hint and falls through to the orchestrator's 15/30/60 ladder rather
# than being retried into the same wall sixty seconds later. Which wording marks which
# is not documented, so the daily hints are the conservative side of the split (a
# per-minute limit misread as daily costs waiting, not money).
BEDROCK_THROTTLE_HINTS = (
    "throttling error", "throttlingexception", "too many requests",
    "too many tokens",
)
BEDROCK_DAILY_HINTS = ("daily", "per day", "per-day", "24 hour", "24-hour")
BEDROCK_PER_MINUTE_BACKOFF_S = 60

_RETRY_AFTER_RE = re.compile(r"retry[- ]after[:\s]+(\d+)", re.IGNORECASE)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_pi_usage(usage: dict) -> dict[str, int]:
    """Project Pi's usage object onto the harness token counters.

    Pi shape: {input, output, cacheRead, cacheWrite, cacheWrite1h?, reasoning?,
    totalTokens, cost{...}}. `reasoning` is a subset of `output`; `cacheWrite1h` is the
    Anthropic-only 1-hour subset of `cacheWrite` (the remainder is 5-minute, which is
    Pi's default retention, used throughout). `reasoning` is absent on the Bedrock Converse
    route and reads 0 there; see the module docstring.
    """
    usage = usage or {}
    write_total = int(usage.get("cacheWrite", 0) or 0)
    write_1h = int(usage.get("cacheWrite1h", 0) or 0)
    return {
        "input_tokens": int(usage.get("input", 0) or 0),
        "output_tokens": int(usage.get("output", 0) or 0),
        "cache_creation_input_tokens": write_total,
        "cache_creation_5m_input_tokens": max(write_total - write_1h, 0),
        "cache_creation_1h_input_tokens": write_1h,
        "cache_read_input_tokens": int(usage.get("cacheRead", 0) or 0),
        "thinking_tokens": int(usage.get("reasoning", 0) or 0),
    }


def classify_pi_error(text: str) -> BackendError:
    """Pi/vendor error text -> the harness taxonomy, with the wait attached when the
    text says anything about one.

    Three sources of "how long", in decreasing order of authority: an explicit
    `Retry-After` (a real number from the provider), the Bedrock per-minute rule of thumb
    (a throttle with no reset time, whose window is nonetheless known to be a minute),
    and nothing at all — which leaves the orchestrator's 15/30/60 ladder. The ordering
    matters: a Bedrock-shaped message that *does* carry a Retry-After must be believed
    rather than rounded to sixty seconds.
    """
    lower = (text or "").lower()
    throttled = any(h in lower for h in BEDROCK_THROTTLE_HINTS)
    if throttled or any(h in lower for h in USAGE_LIMIT_HINTS):
        m = _RETRY_AFTER_RE.search(text or "")
        resets = int(time.time()) + int(m.group(1)) if m else None
        per_minute = (
            resets is None
            and throttled
            and not any(h in lower for h in BEDROCK_DAILY_HINTS)
        )
        return UsageLimit(
            text,
            reset_at=text if "retry" in lower else None,
            resets_at_epoch=resets,
            backoff_s=BEDROCK_PER_MINUTE_BACKOFF_S if per_minute else None,
        )
    if any(h in lower for h in MISSING_MODEL_HINTS):
        return ModelUnavailable(text)
    return BackendError(f"pi returned an error: {text}")


def map_stop_reason(message: dict, refusal_markers: tuple[str, ...] | list[str]) -> str:
    """Pi StopReason -> the harness vocabulary.

    stop -> end_turn, length -> max_tokens, toolUse -> tool_use. A vendor
    content-filter marker in rawStopReason or errorMessage maps to "refusal"
    (per-dialect markers from data/registry/providers.yaml). Plain errors are not mapped
    here — the caller raises via `classify_pi_error` instead.
    """
    raw = (message.get("rawStopReason") or "").lower()
    err = (message.get("errorMessage") or "").lower()
    for marker in refusal_markers:
        if marker.lower() in raw or marker.lower() in err:
            return "refusal"
    return {
        "stop": "end_turn",
        "length": "max_tokens",
        "toolUse": "tool_use",
    }.get(message.get("stopReason"), message.get("stopReason") or "end_turn")


def _terminate(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


@dataclass
class PiRuntime:
    """Run-scoped Pi context shared by the run's sessions (built by
    ai_intelligibility_collect.backends.providers): the generated agent dir, the session store, the process
    environment, and the hook that stops the run's key proxy."""

    run_dir: Path
    agent_dir: Path
    session_dir: Path
    env_overrides: dict[str, str] = field(default_factory=dict)
    # Env vars removed from the subprocess: every provider key (the Pi process must
    # hold no secrets) plus nested-session markers.
    strip_env: tuple[str, ...] = ()
    # Whole families removed by prefix — `AWS_*` for Bedrock, where an
    # ambient variable could silently change whose account pays (ai_intelligibility_collect.backends.providers
    # PI_STRIP_ENV_PREFIXES). Stripping happens before `env_overrides` is applied, so
    # the harness can strip a family and then set one member of it.
    strip_env_prefixes: tuple[str, ...] = ()
    version_line: str = "unknown"
    pi_executable: str = "pi"
    # Prepended to every `pi` invocation. Empty except in the sandboxed code setting,
    # where it is `sandbox-exec -f <profile>` (ai_intelligibility_collect.harness.sandbox_macos): macOS refuses
    # nested profiles, so the sandbox has to go on at the top of the tree, once.
    command_prefix: tuple[str, ...] = ()
    on_close: Callable[[], None] | None = None
    _closed: bool = field(default=False, init=False, repr=False)

    def subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        for var in self.strip_env:
            env.pop(var, None)
        if self.strip_env_prefixes:
            for var in [v for v in env if v.startswith(self.strip_env_prefixes)]:
                env.pop(var, None)
        env.update(self.env_overrides)
        return env

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.on_close is not None:
            self.on_close()


# --- event adaptation ------------------------------------------------------------------

def _adapt_content_block(block: dict) -> dict | None:
    kind = block.get("type")
    if kind == "text":
        return {"type": "text", "text": block.get("text") or ""}
    if kind == "thinking":
        return {"type": "thinking", "thinking": block.get("thinking") or ""}
    if kind == "toolCall":
        return {
            "type": "tool_use",
            "id": block.get("id"),
            "name": block.get("name"),
            "input": block.get("arguments"),
        }
    return None


def adapt_message(message: dict, uuid: str) -> dict | None:
    """One Pi message -> one harness event (the contract in ai_intelligibility_collect.backends.base.Session).

    Assistant messages become "assistant" events with text/thinking/tool_use blocks in
    the model's own order; toolResult messages become "user" events with a tool_result
    block. User messages (the prompt this harness just sent) yield nothing. Pi has no
    subagents, so parent_tool_use_id is always None.
    """
    role = message.get("role")
    if role == "assistant":
        blocks = [b for b in map(_adapt_content_block, message.get("content") or []) if b]
        return {
            "type": "assistant",
            "parent_tool_use_id": None,
            "uuid": uuid,
            "message": {"content": blocks},
        }
    if role == "toolResult":
        return {
            "type": "user",
            "parent_tool_use_id": None,
            "uuid": uuid,
            "message": {"content": [{
                "type": "tool_result",
                "tool_use_id": message.get("toolCallId"),
                "content": message.get("content"),
                "is_error": bool(message.get("isError")),
            }]},
        }
    return None


class _EntryIdMap:
    """Aligns stream messages with session-file entries to recover entry ids.

    Entries and streamed messages share (role, timestamp) in the same order; a pointer
    walk assigns each streamed message the next matching entry id. Messages Pi never
    persisted (e.g. a turn cut off mid-write) fall back to a synthetic `ts<timestamp>`
    id, which no session entry can collide with.
    """

    def __init__(self, session_file: Path | None) -> None:
        self.entries: list[tuple[str, int, str]] = []
        self._pos = 0
        if session_file is None or not session_file.exists():
            return
        for line in session_file.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") != "message":
                continue
            msg = rec.get("message") or {}
            self.entries.append((msg.get("role"), int(msg.get("timestamp") or 0), rec.get("id")))

    def id_for(self, message: dict) -> str:
        key = (message.get("role"), int(message.get("timestamp") or 0))
        for i in range(self._pos, len(self.entries)):
            if (self.entries[i][0], self.entries[i][1]) == key:
                self._pos = i + 1
                return self.entries[i][2]
        return f"ts{message.get('timestamp')}"


# --- the session -----------------------------------------------------------------------

@dataclass
class PiSession:
    """One Pi conversation with one model, both settings.

    `tools_enabled=False` passes `--no-tools` (the chat setting and the simulator);
    True leaves Pi's built-in tool set (read/bash/edit/write/grep/find/ls) in place —
    "the model as a minimal agent" is the code setting's condition. `system_prompt=None`
    keeps Pi's default agent prompt (code setting); a string replaces it (chat).
    """

    runtime: PiRuntime
    provider: str
    model_api_id: str
    system_prompt: str | None
    cwd: Path
    tools_enabled: bool = False
    thinking: str = "medium"
    refusal_markers: tuple[str, ...] = ()
    max_tokens: int | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    session_id: str = field(default_factory=lambda: str(uuid_mod.uuid4()))
    # Within-episode budget guard.
    # When set, called once per assistant message *as the episode streams* with
    # (model_api_id, normalized usage for that message); a non-None return is the
    # abort reason: the subprocess is terminated, the partial episode is salvaged
    # from the session file like a timeout, and EpisodeBudgetExceeded is raised.
    # The money seen by the guard is already spent — aborting bounds the *next*
    # call, so the overshoot granularity is one API call, not one episode.
    episode_guard: Callable[[str, dict], str | None] | None = None

    _started: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.cwd = Path(self.cwd)
        self.cwd.mkdir(parents=True, exist_ok=True)
        if self.thinking not in THINKING_LEVELS:
            raise ValueError(f"unknown thinking level {self.thinking!r}")

    @property
    def system_prompt_sha256(self) -> str:
        if self.system_prompt is None:
            return "pi_default"
        return sha256_text(self.system_prompt)

    def _build_command(self, prompt_in_argv: bool, prompt: str) -> list[str]:
        cmd = [
            *self.runtime.command_prefix,
            self.runtime.pi_executable, "--mode", "json", "-p",
            "--session-id", self.session_id,
            "--session-dir", str(self.runtime.session_dir),
            *ISOLATION_FLAGS,
            "--provider", self.provider,
            "--model", self.model_api_id,
            "--thinking", self.thinking,
        ]
        if not self.tools_enabled:
            cmd.append("--no-tools")
        if self.system_prompt is not None:
            cmd += ["--system-prompt", self.system_prompt]
        if prompt_in_argv:
            cmd += ["--", prompt]
        return cmd

    # -- starting and reading the subprocess --

    def _spawn(self, user_text: str) -> tuple[subprocess.Popen, bool]:
        in_argv = len(user_text.encode("utf-8", errors="replace")) <= ARGV_PROMPT_LIMIT
        cmd = self._build_command(in_argv, user_text)
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL if in_argv else subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=str(self.cwd),
                env=self.runtime.subprocess_env(),
            )
        except FileNotFoundError as e:
            raise BackendError("`pi` CLI not found on PATH") from e
        if not in_argv:
            proc.stdin.write(user_text)  # type: ignore[union-attr]
            proc.stdin.close()  # type: ignore[union-attr]
        return proc, in_argv

    def _run_turn(self, user_text: str, timeout_s: int | None) -> tuple[list[dict], str, int]:
        """Run one subprocess to completion under a total wall-clock budget for the turn.

        NOTE: `deadline` is set once from `started` and is never extended when a line
        arrives, so this is a hard cap on how long one agent episode may run, not a
        stall detector. A healthily streaming episode is cut off at the deadline just
        as a stuck one is. Do not mistake it for a gap-between-lines timeout: in the
        original collection three code cells were lost to this cap, all on heavy
        agents that were still emitting several events per second when killed.

        Returns (raw Pi events, stderr, duration_ms); raises BackendTimeout carrying
        nothing — the caller salvages the partial turn from the session file."""
        deadline_s = timeout_s if timeout_s is not None else self.timeout_s
        started = time.monotonic()
        proc, _ = self._spawn(user_text)

        lines: queue.Queue = queue.Queue()

        def pump() -> None:
            try:
                for line in proc.stdout:  # type: ignore[union-attr]
                    lines.put(line)
            finally:
                lines.put(None)

        threading.Thread(target=pump, daemon=True).start()

        events: list[dict] = []
        deadline = started + deadline_s
        timed_out = False
        abort_reason: str | None = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                line = lines.get(timeout=min(remaining, 5.0))
            except queue.Empty:
                continue
            if line is None:
                break
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            events.append(event)
            # The guard sees each assistant message the moment Pi reports it, so an
            # over-budget episode is cut before its *next* call rather than at the
            # turn boundary. Guarded here, not in send_streaming: the enforcement
            # has to happen while the subprocess is still spending.
            if self.episode_guard is not None and event.get("type") == "message_end":
                msg = event.get("message") or {}
                if msg.get("role") == "assistant":
                    abort_reason = self.episode_guard(
                        msg.get("model") or self.model_api_id,
                        normalize_pi_usage(msg.get("usage") or {}),
                    )
                    if abort_reason is not None:
                        break

        if timed_out:
            _terminate(proc)
            raise BackendTimeout(
                f"pi exceeded the {deadline_s}s per-turn timeout "
                f"after {len(events)} events"
            )
        if abort_reason is not None:
            _terminate(proc)
            raise EpisodeBudgetExceeded(
                f"within-episode budget guard ended the episode "
                f"after {len(events)} events: {abort_reason}"
            )

        proc.wait(timeout=30)
        stderr = (proc.stderr.read() if proc.stderr else "") or ""
        duration_ms = int((time.monotonic() - started) * 1000)

        if not events:
            # A startup-level failure (bad key, dead upstream, unknown model) surfaces
            # on stderr with no event stream; classify it like an in-stream error.
            detail = stderr.strip()[:500] or f"exit {proc.returncode}, empty output"
            raise classify_pi_error(f"pi produced no JSON events: {detail}")
        return events, stderr, duration_ms

    # -- turn assembly --

    def session_file(self) -> Path | None:
        matches = sorted(self.runtime.session_dir.glob(f"*_{self.session_id}.jsonl"))
        return matches[0] if matches else None

    def _episode_messages(self, events: list[dict]) -> list[dict]:
        """The episode's persisted-order messages: every assistant/toolResult
        `message_end` (final, authoritative — docs/json.md)."""
        out = []
        for e in events:
            if e.get("type") != "message_end":
                continue
            msg = e.get("message") or {}
            if msg.get("role") in ("assistant", "toolResult"):
                out.append(msg)
        return out

    def _completion(self, events: list[dict], duration_ms: int,
                    id_map: _EntryIdMap) -> tuple[list[dict], Completion]:
        messages = self._episode_messages(events)
        assistants = [m for m in messages if m.get("role") == "assistant"]
        if not assistants:
            raise BackendError("pi stream ended with no assistant message")

        errored = next((m for m in assistants if m.get("stopReason") in ("error", "aborted")), None)
        if errored is not None:
            text = errored.get("errorMessage") or errored.get("rawStopReason") or "unknown"
            if map_stop_reason(errored, self.refusal_markers) != "refusal":
                raise classify_pi_error(
                    text if errored.get("stopReason") == "error" else f"aborted: {text}"
                )

        adapted = []
        uuid_by_id = {}
        for msg in messages:
            uid = id_map.id_for(msg)
            uuid_by_id[id(msg)] = uid
            event = adapt_message(msg, uid)
            if event is not None:
                adapted.append(event)

        final = assistants[-1]
        usage_total: dict[str, int] = {}
        model_usage: dict[str, dict] = {}
        for m in assistants:
            u = normalize_pi_usage(m.get("usage") or {})
            for k, v in u.items():
                usage_total[k] = usage_total.get(k, 0) + v
            bucket = model_usage.setdefault(m.get("model") or self.model_api_id, {})
            for camel, norm in (
                ("inputTokens", "input_tokens"),
                ("outputTokens", "output_tokens"),
                ("cacheReadInputTokens", "cache_read_input_tokens"),
                ("cacheCreationInputTokens", "cache_creation_input_tokens"),
                ("cache_creation_5m_input_tokens", "cache_creation_5m_input_tokens"),
                ("cache_creation_1h_input_tokens", "cache_creation_1h_input_tokens"),
            ):
                bucket[camel] = bucket.get(camel, 0) + u[norm]

        text = "\n\n".join(
            b.get("text", "") for b in (final.get("content") or [])
            if isinstance(b, dict) and b.get("type") == "text"
        ).strip()

        completion = Completion(
            text=text,
            stop_reason=map_stop_reason(final, self.refusal_markers),
            usage=usage_total,
            model_reported=final.get("responseModel") or final.get("model"),
            cost_usd=None,  # ai_intelligibility_collect.pricing is the single cost authority; Pi costs are zeroed
            session_id=self.session_id,
            raw={
                "modelUsage": model_usage,
                "uuid": uuid_by_id.get(id(final)),
                "duration_ms": duration_ms,
                "max_output_tokens_reported": self.max_tokens,
                "pi_stop_reason": final.get("stopReason"),
                "raw_stop_reason": final.get("rawStopReason"),
                "response_id": final.get("responseId"),
                "api": final.get("api"),
                "provider": final.get("provider"),
                "assistant_messages": len(assistants),
            },
        )
        return adapted, completion

    # -- public API --

    def _rotate_if_unstarted(self) -> None:
        """Take a fresh session id after a *first* call failed, so a retry does not
        resume a session file that may already hold the failed exchange. Only safe
        while no call has completed. (Whether Pi persists a *mid-session* failed turn
        — which would put the retried user message into context twice — has not been
        checked.)"""
        if not self._started:
            self.session_id = str(uuid_mod.uuid4())

    def send(self, user_text: str) -> Completion:
        try:
            events, _stderr, duration_ms = self._run_turn(user_text, None)
            _adapted, completion = self._completion(events, duration_ms,
                                                    _EntryIdMap(self.session_file()))
        except BackendError:
            self._rotate_if_unstarted()
            raise
        self._started = True
        return completion

    def send_streaming(
        self,
        user_text: str,
        on_event: Callable[[dict], None] | None = None,
        timeout_s: int | None = None,
    ) -> tuple[list[dict], Completion]:
        """One agent episode; returns the adapted harness events plus the Completion.

        Events are replayed to `on_event` after the subprocess exits (see the module
        docstring for why). On a per-turn timeout whatever the session file managed to
        persist is replayed first, so the caller can record the partial episode, then
        `BackendTimeout` is raised.
        """
        try:
            events, _stderr, duration_ms = self._run_turn(user_text, timeout_s)
            adapted, completion = self._completion(events, duration_ms,
                                                   _EntryIdMap(self.session_file()))
        except (BackendTimeout, EpisodeBudgetExceeded):
            # Same salvage contract for both cut-off shapes: whatever the session
            # file persisted is replayed so the caller records the partial episode.
            self._replay_partial(on_event)
            self._rotate_if_unstarted()
            raise
        except BackendError:
            self._rotate_if_unstarted()
            raise
        self._started = True
        if on_event is not None:
            for event in adapted:
                on_event(event)
        return adapted, completion

    def _replay_partial(self, on_event: Callable[[dict], None] | None) -> None:
        if on_event is None:
            return
        session_file = self.session_file()
        if session_file is None:
            return
        try:
            for line in session_file.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if rec.get("type") != "message":
                    continue
                event = adapt_message(rec.get("message") or {}, rec.get("id"))
                if event is not None:
                    on_event(event)
        except (OSError, ValueError):
            pass  # a partial record is best-effort by definition

    def request_config(self) -> dict:
        return {
            "model": self.model_api_id,
            "provider": self.provider,
            "tools": "pi_default" if self.tools_enabled else "none",
            "system_prompt_sha256": self.system_prompt_sha256,
            "pi_session_id": self.session_id,
            "thinking": self.thinking,
            "max_tokens": self.max_tokens,
            "session_dir": str(self.runtime.session_dir),
            "isolation_flags": list(ISOLATION_FLAGS),
            "episode_guard": self.episode_guard is not None,
            # `sandbox-exec -f <profile>` in the sandboxed code setting, empty otherwise.
            "command_prefix": list(self.runtime.command_prefix),
        }

    def archive_session(self, dest: Path, remove_original: bool = False) -> Path | None:
        """Copy the Pi session file to its canonical run-directory name and release the
        run's proxy. The original lives under `<rundir>/pi_sessions/` already, so
        nothing is removed by default."""
        try:
            src = self.session_file()
            if src is None:
                return None
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            if remove_original:
                src.unlink()
            return dest
        finally:
            self.runtime.close()

    def close(self) -> None:
        self.runtime.close()
