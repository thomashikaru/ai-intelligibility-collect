"""Backend-agnostic completion result, error taxonomy, and session protocol.

The harness (`ai_intelligibility_collect.harness.chat` and the code runner) only ever sees
these types, so another backend (a direct Messages-API client, say) can be added without
touching the turn loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class BackendError(RuntimeError):
    """A backend call failed in a way the harness may retry."""


class BackendTimeout(BackendError):
    """The backend did not answer within the configured timeout."""


class EpisodeBudgetExceeded(BackendError):
    """A within-episode budget guard ended an agent episode early (every
    between-turns bound is episode-granular, and one real-repo episode once overran a
    $0.50 limit, reaching $3.80).

    Never retryable: the aborted episode's calls are already billed, and a retry
    would pay for the same work again. The partial episode is salvaged from the
    session file before this is raised, exactly like a BackendTimeout."""


class ModelUnavailable(BackendError):
    """The requested model is not served for this account/key. Never retryable."""


class UsageLimit(BackendError):
    """A provider rate limit or usage quota is exhausted.

    Not handled here: the run aborts and the orchestrator (`harness.runner`) decides
    when to resume. `reset_at` carries whatever reset hint the provider put in its error
    text, verbatim and unparsed — the exact wording is not documented and varies.

    `resets_at_epoch` is the machine-readable one: an absolute reopening time in unix
    seconds (for example from a `Retry-After`). When the backend has one it is attached
    here so the orchestrator can sleep exactly as long as the window needs instead of
    falling back to blind 15/30/60-minute backoff.

    `backoff_s` is for providers that say "wait" without saying until when: Bedrock's
    `ThrottlingException` carries no Retry-After and no reset time, but a per-minute
    quota is known to reopen within the minute, so the classifier attaches the wait
    itself. `resets_at_epoch` still wins when both are present — an actual reopening
    time beats a rule of thumb.
    """

    def __init__(
        self,
        message: str,
        reset_at: str | None = None,
        resets_at_epoch: int | None = None,
        backoff_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.reset_at = reset_at
        self.resets_at_epoch = resets_at_epoch
        self.backoff_s = backoff_s


@dataclass(frozen=True)
class Completion:
    """One assistant (or human-simulator) response.

    `usage` is normalized to the Messages-API key names regardless of backend:
    `input_tokens`, `output_tokens`, `cache_creation_input_tokens`,
    `cache_read_input_tokens`, `thinking_tokens`.

    """

    text: str
    stop_reason: str | None
    usage: dict[str, int]
    model_reported: str | None
    cost_usd: float | None
    session_id: str | None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def is_refusal(self) -> bool:
        return self.stop_reason == "refusal"

    @property
    def is_truncated(self) -> bool:
        return self.stop_reason == "max_tokens"


class Session(Protocol):
    """A stateful multi-turn conversation with one model.

    Implementations keep their own view of the history, so the harness never has to
    transpose roles: it just shuttles text between two sessions.

    The raw-key contract: `Completion.raw` carries
    at least `modelUsage` ({api_id: {inputTokens, outputTokens, cacheReadInputTokens,
    cacheCreationInputTokens, ...}} — what cost is computed from), `uuid` (the backend's
    id for the reply record, used in transcript raw_refs), `duration_ms`, and
    `max_output_tokens_reported`.

    The event contract (code setting, `send_streaming`): events are dicts in the shape
    the harness's `TurnCapture` consumes — the harness's own format, which every backend
    adapts to:

        {"type": "assistant", "parent_tool_use_id": None, "uuid": <id>,
         "message": {"content": [{"type": "text"|"thinking"|"tool_use", ...}]}}
        {"type": "user", "parent_tool_use_id": None, "uuid": <id>,
         "message": {"content": [{"type": "tool_result", "tool_use_id": ...,
                                  "content": ..., "is_error": ...}]}}

    Block fields follow the Messages API: text blocks carry `text`, tool_use blocks
    carry `name`/`input`/`id`, tool_result content is a string or a list of text blocks.
    Events with a non-None `parent_tool_use_id` are subagent output and excluded from
    the analysed turn (Pi has no subagents, so its adapter always emits None).
    """

    session_id: str

    def send(self, user_text: str) -> Completion:
        """Send one user message and return the assistant response."""
        ...

    def request_config(self) -> dict:
        """The subset of `meta.request_config` this session is responsible for."""
        ...

    def archive_session(self, dest, remove_original: bool = True):
        """Copy this session's persisted backend transcript into the run directory.

        Returns the destination path, or None when the backend kept no session file.
        Must be safe to call after a failed run: a failure while archiving provenance
        never turns a completed run into a failed one.
        """
        ...


def normalize_usage(usage: dict) -> dict[str, int]:
    """Project a Messages-API-shaped or CLI-shaped usage dict onto our token counters.

    Thinking tokens live at `output_tokens_details.thinking_tokens` when the API reports
    them; they are *included* in `output_tokens`, so they are recorded alongside rather
    than added.

    Cache-creation tokens are split by TTL from `usage.cache_creation` when present,
    because the two are billed differently (1.25x base input for a 5-minute write, 2x
    for a 1-hour write). Collapsing the two would misstate the cost ledger whenever a
    caller writes 1-hour entries.
    """
    usage = usage or {}
    details = usage.get("output_tokens_details") or {}
    creation = usage.get("cache_creation") or {}
    return {
        "input_tokens": int(usage.get("input_tokens", usage.get("inputTokens", 0)) or 0),
        "output_tokens": int(usage.get("output_tokens", usage.get("outputTokens", 0)) or 0),
        "cache_creation_input_tokens": int(
            usage.get("cache_creation_input_tokens", usage.get("cacheCreationInputTokens", 0)) or 0
        ),
        "cache_creation_5m_input_tokens": int(creation.get("ephemeral_5m_input_tokens", 0) or 0),
        "cache_creation_1h_input_tokens": int(creation.get("ephemeral_1h_input_tokens", 0) or 0),
        "cache_read_input_tokens": int(
            usage.get("cache_read_input_tokens", usage.get("cacheReadInputTokens", 0)) or 0
        ),
        "thinking_tokens": int(details.get("thinking_tokens", 0) or 0),
    }
