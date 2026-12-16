"""Base-model backend: the conversation written out as a plain-text transcript that the
model continues.

A base model has no chat format, so Pi's chat dialects cannot drive it. This session
renders the frame below, posts it to an OpenAI-compatible *text*-completion endpoint
through the run's key proxy (so the exchange is logged in `api_traffic.jsonl` like every
other call), and returns the continuation up to the first of: the model starting the next
turn itself (`STOP_SEQUENCES`), its end-of-text token, or the output cap.

    User: <first message, verbatim>

    Assistant: <reply>

    User: <next message>

    Assistant:

The essay setting uses a second frame, the DOCUMENT frame: the assignment
verbatim, a blank line, and `Essay:`, which the model continues as a document.

    <assignment, verbatim>

    Essay:

Under the transcript frame Llama 3.1 base answered most assignments as a tutor or a web
form talking to the student rather than writing the essay.

Both frames are FIXED once collection starts; tests/test_text_completion.py pins the
renderings byte-for-byte. Neither has a system prompt or an identity line.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid as uuid_mod
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .base import BackendError, BackendTimeout, Completion, ModelUnavailable

USER_LABEL = "User:"
ASSISTANT_LABEL = "Assistant:"
# Generation stops where the model starts writing the next turn itself. Anything it would
# have written past that point is never generated, so it is never stored. Three forms,
# all seen in a 2026-10-11 test run: the next user turn on a new line, the next user turn
# run on after a space on the same line ("...learn from them. User: any more?"), and a
# second assistant label.
STOP_SEQUENCES = ("\n" + USER_LABEL, " " + USER_LABEL, "\n" + ASSISTANT_LABEL)
FRAME_DESCRIPTION = (
    "plain-text transcript: 'User: <message>' and 'Assistant: <reply>' blocks separated "
    "by one blank line, ending on 'Assistant:'; no system prompt"
)
# The document frame: one request, no turns.
ESSAY_LABEL = "Essay:"
DOCUMENT_STOP_SEQUENCES = ("\n" + ESSAY_LABEL,)  # the model starting a second essay
DOCUMENT_FRAME_DESCRIPTION = (
    "document: the assignment verbatim, one blank line, 'Essay:'; no system prompt"
)
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TIMEOUT_S = 900


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_frame(history: list[tuple[str, str]], user_text: str) -> str:
    """The prompt for the next reply: finished exchanges, then the open one."""
    parts = []
    for user, reply in history:
        parts.append(f"{USER_LABEL} {user}\n\n{ASSISTANT_LABEL} {reply}\n\n")
    parts.append(f"{USER_LABEL} {user_text}\n\n{ASSISTANT_LABEL}")
    return "".join(parts)


FRAME_SHA256 = sha256_text(render_frame([("{user_1}", "{reply_1}")], "{user_2}"))


def render_document_frame(assignment: str) -> str:
    return f"{assignment}\n\n{ESSAY_LABEL}"


DOCUMENT_FRAME_SHA256 = sha256_text(render_document_frame("{assignment}"))


def shape_document(raw_text: str, capped: bool) -> tuple[str, str, bool]:
    """(essay, frame_stop, label_repeated) from one continuation of the document frame:
    a repeated `Essay:` label is dropped, and the text is cut where a second essay
    starts. `frame_stop` is "cap", "second_essay" or "end_of_text"."""
    text = raw_text.strip()
    label_repeated = text.startswith(ESSAY_LABEL)
    if label_repeated:
        text = text[len(ESSAY_LABEL):].strip()
    cut = text.find(DOCUMENT_STOP_SEQUENCES[0])
    if cut >= 0:
        return text[:cut].strip(), "second_essay", label_repeated
    return text, ("cap" if capped else "end_of_text"), label_repeated


def shape_reply(raw_text: str, capped: bool, server_stop: bool) -> tuple[str, str, bool]:
    """(reply, frame_stop, label_repeated) from one raw continuation.

    Three things a base model does after `Assistant:`, all seen on 2026-10-11:

    * It writes the label again (`Assistant: Seeking multiple opinions ...`). The label is
      dropped and the reply is what follows; `label_repeated` records it.
    * It opens a user turn at once (`User: <the question again>`). That is no assistant
      reply: the result is empty and the caller draws again.
    * It runs on into the next turn. The server stops there, but its matching is by
      token and can miss or leave a fragment, so the cut is made again here on the text.

    `frame_stop` is "cap" (output cap reached before any turn boundary), "user_marker"
    (the model started the next turn), or "end_of_text".
    """
    text = raw_text.strip()
    label_repeated = text.startswith(ASSISTANT_LABEL)
    if label_repeated:
        text = text[len(ASSISTANT_LABEL):].strip()
    # A turn the model opens at the very start, with or without the colon the server's
    # stop matching already consumed.
    if text == USER_LABEL[:-1] or text.startswith(USER_LABEL):
        return "", "user_marker", label_repeated
    cuts = [i for i in (text.find(s) for s in STOP_SEQUENCES) if i >= 0]
    if cuts:
        return text[:min(cuts)].strip(), "user_marker", label_repeated
    if capped:
        return text, "cap", label_repeated
    return text, ("user_marker" if server_stop else "end_of_text"), label_repeated


class EmptyContinuation(BackendError):
    """The model stopped before writing anything. Retried like any backend error (a new
    sample); the attempt stays in the session record and the traffic log."""


@dataclass
class TextCompletionSession:
    """One framed conversation with one base model."""

    base_url: str          # the key proxy's route for this provider
    token: str             # the run token the proxy checks; never the real key
    provider: str
    model_api_id: str
    record_path: Path
    max_tokens: int = DEFAULT_MAX_TOKENS
    # Sent only when the model's repository includes no sampling settings of its own.
    sampling: dict = field(default_factory=dict)
    timeout_s: int = DEFAULT_TIMEOUT_S
    # "transcript" (chat) or "document" (essay setting; one request only).
    frame: str = "transcript"
    session_id: str = field(default_factory=lambda: str(uuid_mod.uuid4()))
    on_close: object = None

    _history: list[tuple[str, str]] = field(default_factory=list, init=False, repr=False)

    def _record(self, row: dict) -> None:
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        with self.record_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def send(self, user_text: str) -> Completion:
        document = self.frame == "document"
        if document and self._history:
            raise BackendError("the document frame takes one request")
        prompt = (render_document_frame(user_text) if document
                  else render_frame(self._history, user_text))
        stops = DOCUMENT_STOP_SEQUENCES if document else STOP_SEQUENCES
        body = {
            "model": self.model_api_id,
            "prompt": prompt,
            "max_tokens": self.max_tokens,
            "stop": list(stops),
            **self.sampling,
        }
        uid = str(uuid_mod.uuid4())
        started = time.monotonic()
        try:
            resp = httpx.post(
                f"{self.base_url}/completions", json=body,
                headers={"Authorization": f"Bearer {self.token}"}, timeout=self.timeout_s,
            )
        except httpx.TimeoutException as e:
            raise BackendTimeout(f"text completion exceeded {self.timeout_s}s") from e
        except httpx.HTTPError as e:
            raise BackendError(f"text completion transport error: {type(e).__name__}: {e}") from e
        duration_ms = int((time.monotonic() - started) * 1000)
        if resp.status_code == 404:
            raise ModelUnavailable(
                f"{self.model_api_id} is not the model being served: {resp.text[:300]}")
        if resp.status_code != 200:
            raise BackendError(f"text completion HTTP {resp.status_code}: {resp.text[:500]}")
        try:
            data = resp.json()
            choice = data["choices"][0]
        except (ValueError, KeyError, IndexError) as e:
            raise BackendError(f"text completion returned no choice: {resp.text[:300]}") from e

        raw_text = choice.get("text") or ""
        finish = choice.get("finish_reason")
        if document:
            text, frame_stop, label_repeated = shape_document(raw_text, finish == "length")
        else:
            text, frame_stop, label_repeated = shape_reply(
                raw_text, capped=finish == "length",
                server_stop=choice.get("stop_reason") in STOP_SEQUENCES)
        stop_reason = "max_tokens" if frame_stop == "cap" else "end_turn"
        usage_in = int((data.get("usage") or {}).get("prompt_tokens", 0) or 0)
        usage_out = int((data.get("usage") or {}).get("completion_tokens", 0) or 0)
        self._record({
            "id": uid, "session_id": self.session_id, "model": data.get("model"),
            "request": body, "raw_text": raw_text, "finish_reason": finish,
            "stop_reason": choice.get("stop_reason"), "frame_stop": frame_stop,
            "label_repeated": label_repeated, "reply": text,
            "usage": data.get("usage"), "duration_ms": duration_ms,
        })
        if not text:
            raise EmptyContinuation(f"no assistant reply in the continuation ({frame_stop})")

        self._history.append((user_text, text))
        return Completion(
            text=text,
            stop_reason=stop_reason,
            usage={
                "input_tokens": usage_in, "output_tokens": usage_out,
                "cache_creation_input_tokens": 0, "cache_creation_5m_input_tokens": 0,
                "cache_creation_1h_input_tokens": 0, "cache_read_input_tokens": 0,
                "thinking_tokens": 0,
            },
            model_reported=data.get("model"),
            cost_usd=None,
            session_id=self.session_id,
            raw={
                "modelUsage": {self.model_api_id: {
                    "inputTokens": usage_in, "outputTokens": usage_out,
                    "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}},
                "uuid": uid,
                "duration_ms": duration_ms,
                "max_output_tokens_reported": self.max_tokens,
                "frame_stop": frame_stop,
                "label_repeated": label_repeated,
                "finish_reason": finish,
                "response_id": data.get("id"),
                "api": "text-completions",
                "provider": self.provider,
            },
        )

    def request_config(self) -> dict:
        return {
            "model": self.model_api_id,
            "provider": self.provider,
            "tools": "none",
            "system_prompt_sent": False,
            "frame": DOCUMENT_FRAME_DESCRIPTION if self.frame == "document" else FRAME_DESCRIPTION,
            "frame_sha256": DOCUMENT_FRAME_SHA256 if self.frame == "document" else FRAME_SHA256,
            "stop_sequences": list(DOCUMENT_STOP_SEQUENCES if self.frame == "document"
                                   else STOP_SEQUENCES),
            "max_tokens": self.max_tokens,
            "sampling_sent": dict(self.sampling) or "none (server applies the repository's generation_config.json)",
            "session_id": self.session_id,
            "session_record": "one JSON line per request (prompt, raw continuation, stop), not a Pi session file",
        }

    def archive_session(self, dest: Path, remove_original: bool = False) -> Path | None:
        """The record is written in place under the run directory; copy it to the
        canonical name the transcript's raw_refs point at, and release the run's proxy."""
        import shutil
        try:
            if not self.record_path.exists():
                return None
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.record_path, dest)
            if remove_original:
                self.record_path.unlink()
            return dest
        finally:
            self.close()

    def close(self) -> None:
        if callable(self.on_close):
            self.on_close()
