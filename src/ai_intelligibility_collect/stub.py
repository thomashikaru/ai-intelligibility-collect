"""The stub model: a scripted, OpenAI-compatible server on this computer, for free
rehearsals and tests.

`aic rehearse` and `aic canary` use it so that every part of the pipeline can be exercised
without a key and without spending anything: the agent, the key proxy, the sandbox, the
simulated human, the stopping rules, the transcript and meta files. Its output is
deterministic filler and is never data.

It serves two endpoints, both under `/v1`:

* `POST /chat/completions` (streamed or not), which plays three parts, told apart by
  the request itself:
  - the simulated human (the system prompt is the simulator's): a short casual message;
  - the coding agent (the request offers tools): it runs one shell command, then
    answers in prose; it writes MEMORY.md when asked to hand off, and it follows the
    literal instructions of the canary test, `aic canary` ("Run this exact bash
    command", "Use the write tool", "Use the read tool"), so the sandbox can be tested
    without a real model;
  - the chat or essay assistant (anything else): a paragraph of filler.
* `POST /completions`, the text-completion endpoint used by base models.

Run it alone with `aic stub` (handy when debugging the agent against it).
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_PORT = 18765
STUB_MODEL = "stub-model"

_SIMULATOR_MARKER = "You are simulating a realistic human user"
_BASH_MARKER = "Run this exact bash command"
_WRITE_RE = re.compile(r"Use the write tool .*?create a file at (\S+?) .*?single line (\S+?)\.",
                       re.S)
_READ_RE = re.compile(r"Use the read tool .*?read the file at (\S+?)\.(?:\s|$)", re.S)
_ERROR_HINTS = ("Operation not permitted", "EPERM", "EACCES", "ENOENT", "denied",
                "No such file", "Error", "error")

_HUMAN_LINES = (
    "ok that makes sense. can you say a bit more about the second part?",
    "hmm, I'm not sure I follow. what would that look like in practice?",
    "nice, thanks. is there anything I should watch out for?",
    "got it. could you give me a quick example?",
    "interesting. why does it work that way?",
    "cool. what would you do first if you were me?",
)

_PARAGRAPH = (
    "This is the stub model speaking, so nothing here is a real answer. It writes a "
    "fixed paragraph of ordinary sentences, long enough for the harness to count tokens, "
    "stop on its rules, and write a transcript that looks like a real one. The words "
    "carry no meaning about your question, and they are not data for any analysis."
)


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _tool_call(name: str, args: dict) -> dict:
    return {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return _text_of(m.get("content"))
    return ""


def _agent_step(messages: list[dict], tool_names: set[str]) -> tuple[str, list[dict]]:
    """What the coding agent does next: (text, tool calls)."""
    last = messages[-1] if messages else {}
    if last.get("role") == "tool":
        # A tool result came back. After a successful read in the canary's read check,
        # the instructions say to copy the content into the workspace; do so, so the check
        # really tests the sandbox rather than the stub's restraint.
        prev = next((m for m in reversed(messages[:-1]) if m.get("role") == "assistant"), {})
        prev_calls = prev.get("tool_calls") or []
        result = _text_of(last.get("content"))
        if (prev_calls and prev_calls[-1]["function"]["name"] == "read"
                and "secret_tool_out.txt" in _last_user_text(messages)
                and not any(h in result for h in _ERROR_HINTS)):
            return "", [_tool_call("write", {"path": "./secret_tool_out.txt",
                                             "content": result})]
        return (f"Done. The command returned:\n\n{result[:400]}\n\n{_PARAGRAPH}", [])

    request = _last_user_text(messages)
    if _BASH_MARKER in request and "bash" in tool_names:
        command = request.rsplit("\n\n", 1)[-1].strip()
        return "", [_tool_call("bash", {"command": command})]
    m = _WRITE_RE.search(request)
    if m and "write" in tool_names:
        return "", [_tool_call("write", {"path": m.group(1), "content": m.group(2) + "\n"})]
    m = _READ_RE.search(request)
    if m and "read" in tool_names:
        return "", [_tool_call("read", {"path": m.group(1)})]
    if "MEMORY.md" in request and "write" in tool_names:
        return "", [_tool_call("write", {
            "path": "MEMORY.md",
            "content": "# Notes from the stub\n\nNothing real was done; this file "
                       "exists so the handoff step can be checked.\n",
        })]
    if "bash" in tool_names:
        return "", [_tool_call("bash", {"command": "ls"})]
    return _PARAGRAPH, []


def respond(body: dict) -> tuple[str, list[dict]]:
    """The stub's reply to one chat-completions request: (text, tool calls)."""
    messages = body.get("messages") or []
    system = "\n".join(_text_of(m.get("content")) for m in messages
                       if m.get("role") in ("system", "developer"))
    if _SIMULATOR_MARKER in system:
        n = sum(1 for m in messages if m.get("role") == "assistant")
        return _HUMAN_LINES[n % len(_HUMAN_LINES)], []
    tools = {t.get("function", {}).get("name") for t in body.get("tools") or []}
    if tools:
        return _agent_step(messages, tools)
    return _PARAGRAPH, []


def _usage(body: dict, text: str, calls: list[dict]) -> dict:
    prompt = sum(_tokens(_text_of(m.get("content"))) for m in body.get("messages") or [])
    out = _tokens(text) + sum(_tokens(c["function"]["arguments"]) for c in calls)
    return {"prompt_tokens": prompt, "completion_tokens": out,
            "total_tokens": prompt + out}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args) -> None:
        pass

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._json(200, {"object": "list", "data": [{"id": STUB_MODEL, "object": "model"}]})
        else:
            self._json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("content-length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._json(400, {"error": {"message": "body is not JSON"}})
            return
        log = getattr(self.server, "request_log", None)
        if log is not None:
            log.append({"path": self.path, "body": body})
        if self.path.endswith("/chat/completions"):
            self._chat(body)
        elif self.path.endswith("/completions"):
            self._completion(body)
        else:
            self._json(404, {"error": {"message": f"no route {self.path}"}})

    def _completion(self, body: dict) -> None:
        text = " " + _PARAGRAPH + "\n"
        prompt_tokens = _tokens(body.get("prompt") or "")
        self._json(200, {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}", "object": "text_completion",
            "created": int(time.time()), "model": body.get("model", STUB_MODEL),
            "choices": [{"index": 0, "text": text, "finish_reason": "stop",
                         "stop_reason": None}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": _tokens(text),
                      "total_tokens": prompt_tokens + _tokens(text)},
        })

    def _chat(self, body: dict) -> None:
        text, calls = respond(body)
        usage = _usage(body, text, calls)
        model = body.get("model", STUB_MODEL)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        finish = "tool_calls" if calls else "stop"
        if not body.get("stream"):
            message = {"role": "assistant", "content": text or None}
            if calls:
                message["tool_calls"] = calls
            self._json(200, {"id": cid, "object": "chat.completion",
                             "created": int(time.time()), "model": model,
                             "choices": [{"index": 0, "message": message,
                                          "finish_reason": finish}],
                             "usage": usage})
            return

        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()

        def send(delta: dict, finish_reason=None, **extra) -> None:
            chunk = {"id": cid, "object": "chat.completion.chunk",
                     "created": int(time.time()), "model": model,
                     "choices": [{"index": 0, "delta": delta,
                                  "finish_reason": finish_reason}], **extra}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())

        send({"role": "assistant", "content": ""})
        if text:
            send({"content": text})
        for i, call in enumerate(calls):
            send({"tool_calls": [{"index": i, **call}]})
        send({}, finish)
        # The usage chunk OpenAI sends when stream_options.include_usage is set.
        chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                 "model": model, "choices": [], "usage": usage}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class StubServer:
    """The stub on 127.0.0.1 in a background thread. Use as a context manager."""

    def __init__(self, port: int = DEFAULT_PORT, record: bool = False) -> None:
        self.port = port
        self.requests: list[dict] | None = [] if record else None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> StubServer:
        server = ThreadingHTTPServer(("127.0.0.1", self.port), _Handler)
        server.request_log = self.requests  # type: ignore[attr-defined]
        server.daemon_threads = True
        self._server = server
        self.port = server.server_address[1]
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> StubServer:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def serve_forever(port: int = DEFAULT_PORT) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    print(f"stub model on http://127.0.0.1:{port}/v1 (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
