"""`aic rehearse --routes`: drive the paper's cloud routes end to end, with no key and no bill.

The paper's models were reached through AWS Bedrock and Google Vertex AI. Those routes
rest on behaviour of software this toolkit did not write: that Pi honours a loopback base
URL for them, that it sends the run token where the key proxy expects it, that the AWS
SDK talks HTTP/1.x to the proxy, that the binary event stream survives the proxy, what
request path Google's SDK builds, and what thinking settings arrive upstream. This
module runs all of it against a local stand-in for the vendor (a recorded Bedrock
stream; a fixed Gemini stream), with a canary string where the credential would be.

Routes covered: Claude on Bedrock's Converse API; GPT, GLM and Kimi on Bedrock's
OpenAI-compatible endpoints (Responses and Chat Completions); Gemini on Vertex AI.
What it proves is that requests and responses pass through correctly and have the
right shape, not anything about the models. It is also the fastest way to see exactly
what a route sends before paying for it.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .backends import providers as P
from .backends.keyproxy import EVENT_STREAM_CONTENT_TYPE
from .config import load_model_registry, load_provider_registry
from .paths import DATA_DIR

BEDROCK_FIXTURE = DATA_DIR / "rehearsal" / "bedrock_converse_stream.bin"
# Never real credentials: the strings the proxy injects upstream. Part of what is checked
# is that they never appear in the traffic log or the agent's environment.
CANARY_KEY = "AIC-ROUTE-CANARY-not-a-real-bedrock-key"
CANARY_TOKEN = "AIC-ROUTE-CANARY-not-a-real-access-token"
CANARY_PROJECT = "aic-route-canary-project"

# One streamed Gemini reply, in the shape Vertex sends for streamGenerateContent?alt=sse.
GEMINI_STREAM = (
    b'data: {"candidates": [{"content": {"role": "model", "parts": [{"text": "OK"}]}, '
    b'"finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 12, '
    b'"candidatesTokenCount": 1, "thoughtsTokenCount": 7, "totalTokenCount": 20}, '
    b'"modelVersion": "stub"}\r\n\r\n'
)


# One streamed OpenAI Chat Completions reply, with the usage chunk.
CHAT_COMPLETIONS_STREAM = (
    b'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"stub",'
    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"OK"},'
    b'"finish_reason":null}]}\n\n'
    b'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"stub",'
    b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    b'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"stub",'
    b'"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20,'
    b'"completion_tokens_details":{"reasoning_tokens":7}}}\n\n'
    b'data: [DONE]\n\n'
)

# One streamed OpenAI Responses reply.
_RESP = {"id": "resp_1", "object": "response", "created_at": 0, "model": "stub",
         "status": "in_progress", "output": []}
_ITEM = {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": "OK", "annotations": []}]}
_USAGE = {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20,
          "input_tokens_details": {"cached_tokens": 0},
          "output_tokens_details": {"reasoning_tokens": 7}}
RESPONSES_STREAM = "".join(
    f"event: {name}\ndata: {json.dumps({'type': name, **payload})}\n\n"
    for name, payload in [
        ("response.created", {"sequence_number": 0, "response": _RESP}),
        ("response.output_item.added", {"sequence_number": 1, "output_index": 0,
                                        "item": {**_ITEM, "status": "in_progress",
                                                 "content": []}}),
        ("response.content_part.added", {"sequence_number": 2, "item_id": "msg_1",
                                         "output_index": 0, "content_index": 0,
                                         "part": {"type": "output_text", "text": "",
                                                  "annotations": []}}),
        ("response.output_text.delta", {"sequence_number": 3, "item_id": "msg_1",
                                        "output_index": 0, "content_index": 0,
                                        "delta": "OK"}),
        ("response.output_text.done", {"sequence_number": 4, "item_id": "msg_1",
                                       "output_index": 0, "content_index": 0,
                                       "text": "OK"}),
        ("response.content_part.done", {"sequence_number": 5, "item_id": "msg_1",
                                        "output_index": 0, "content_index": 0,
                                        "part": _ITEM["content"][0]}),
        ("response.output_item.done", {"sequence_number": 6, "output_index": 0,
                                       "item": _ITEM}),
        ("response.completed", {"sequence_number": 7, "response": {
            **_RESP, "status": "completed", "output": [_ITEM], "usage": _USAGE}}),
    ]
).encode()


class _Upstream:
    """A stand-in vendor on 127.0.0.1 that answers every POST with `body` and records
    what arrived."""

    def __init__(self, body: bytes, content_type: str,
                 expected_auth: str | None = None) -> None:
        self.requests: list[dict] = []
        up = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = raw.decode("utf-8", "replace")
                up.requests.append({
                    "path": self.path, "http_version": self.request_version,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": parsed,
                })
                if expected_auth and self.headers.get("authorization") != expected_auth:
                    payload = json.dumps({"message": "AccessDeniedException"}).encode()
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class _Checks:
    def __init__(self, out) -> None:
        self.out = out
        self.results: list[bool] = []

    def __call__(self, label: str, ok: bool, detail: str = "") -> bool:
        self.out(f"    [{'PASS' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))
        self.results.append(bool(ok))
        return ok


def check_bedrock(key: str, registry, providers, out=print, keep: bool = False) -> list[bool]:
    """One chat turn of `key` through its Bedrock route, against the recorded stream."""
    entry = registry[key]
    prov = entry.provider
    up = _Upstream(BEDROCK_FIXTURE.read_bytes(), EVENT_STREAM_CONTENT_TYPE,
                   expected_auth=f"Bearer {CANARY_KEY}")
    # The only edit to the real registry: this provider's upstream points at the stand-in.
    # The dialect, the auth style, the key variable and the model id are what a paid run uses.
    patched = providers.model_copy(deep=True)
    patched.providers[prov].upstream = up.base_url
    key_env = patched[prov].key_env
    run_dir = Path(tempfile.mkdtemp(prefix=f"aic-route-{key}-"))
    previous = os.environ.get(key_env)
    os.environ[key_env] = CANARY_KEY
    check = _Checks(out)
    spec = None
    out(f"  {key} -> {entry.api_id} via {prov} ({patched[prov].api})")
    try:
        spec = P.resolve_backend("pi", run_dir=run_dir, subject=entry, entries=(entry,),
                                 registry=registry, providers=patched)
        session = spec.session_factory(entry, "chat", "subject")(
            model_api_id=entry.api_id, system_prompt="You are a helpful assistant.",
            cwd=run_dir / "cwd", tools="", timeout_s=120,
        )
        completion = session.send("Say OK.")
        check("the turn completes", completion.stop_reason == "end_turn",
              f"stop_reason={completion.stop_reason}")
        usage = completion.usage
        check("usage is mapped onto the harness counters",
              usage.get("input_tokens") == 731 and usage.get("output_tokens") == 24
              and usage.get("cache_creation_input_tokens") == 1088,
              f"in/out/cache-write = {usage.get('input_tokens')}/"
              f"{usage.get('output_tokens')}/{usage.get('cache_creation_input_tokens')}")
        req = up.requests[-1] if up.requests else {}
        check("the AWS SDK reached the proxy over HTTP/1.x",
              str(req.get("http_version", "")).startswith("HTTP/1"),
              req.get("http_version", "nothing arrived"))
        check("the proxy forwarded to the model's Converse path",
              str(req.get("path", "")).endswith(f"/model/{entry.api_id}/converse-stream"),
              req.get("path", ""))
        check("the proxy swapped the run token for the credential",
              (req.get("headers") or {}).get("authorization") == f"Bearer {CANARY_KEY}")
        log_path = run_dir / "api_traffic.jsonl"
        records = [json.loads(line) for line in log_path.read_text().splitlines()]
        body = records[-1]["response_body"]
        events = [f["headers"][":event-type"] for f in body.get("frames", [])]
        check("the traffic log decoded the event stream",
              body.get("_event_stream") is True and "messageStop" in events,
              f"{len(events)} frames")
        logged = log_path.read_text()
        check("no credential in the traffic log", CANARY_KEY not in logged)
        check("no run token in the traffic log", spec.run_token not in logged)
        check("the agent process held no credential",
              key_env not in spec.runtime.subprocess_env())
    except Exception as e:  # noqa: BLE001 - this check exists to report what happened
        check(f"the turn ran at all ({type(e).__name__}: {e})", False)
    finally:
        if spec is not None:
            spec.close()
        up.stop()
        if previous is None:
            os.environ.pop(key_env, None)
        else:
            os.environ[key_env] = previous
        if not keep:
            shutil.rmtree(run_dir, ignore_errors=True)
    return check.results


def check_vertex(key: str, registry, providers, out=print, keep: bool = False) -> list[bool]:
    """A chat turn and a code-shaped turn of `key` through Vertex AI, against a fixed
    Gemini stream: checks the path, the credential swap and the thinking settings."""
    entry = registry[key]
    prov = entry.provider
    up = _Upstream(GEMINI_STREAM, "text/event-stream")
    patched = providers.model_copy(deep=True)
    patched.providers[prov].upstream = up.base_url
    project_env = patched[prov].gcp_project_env
    previous = os.environ.get(project_env)
    os.environ[project_env] = os.environ.get(project_env) or CANARY_PROJECT
    project = os.environ[project_env]
    # The only substitutions: the upstream, and the token source (no Google login).
    real_source, real_problem = P.make_gcp_token_source, P.gcp_credentials_problem
    P.make_gcp_token_source = lambda project: (lambda: CANARY_TOKEN)
    P.gcp_credentials_problem = lambda: None
    run_dir = Path(tempfile.mkdtemp(prefix=f"aic-route-{key}-"))
    check = _Checks(out)
    spec = None
    out(f"  {key} -> {entry.api_id} via {prov}")
    try:
        spec = P.resolve_backend("pi", run_dir=run_dir, subject=entry, entries=(entry,),
                                 registry=registry, providers=patched)
        before = 0
        for label, tools in (("chat", ""), ("code", None)):
            session = spec.session_factory(entry, label, "subject")(
                model_api_id=entry.api_id, system_prompt="You are a helpful assistant.",
                cwd=run_dir / f"cwd-{label}", tools=tools, timeout_s=120,
            )
            completion = session.send("Say OK.")
            check(f"{label}: the turn completes", completion.stop_reason == "end_turn",
                  f"stop_reason={completion.stop_reason}")
            usage = completion.usage
            check(f"{label}: usage mapped (thinking counted inside output)",
                  usage.get("input_tokens") == 12 and usage.get("output_tokens") == 8
                  and usage.get("thinking_tokens") == 7,
                  f"in/out/thinking = {usage.get('input_tokens')}/"
                  f"{usage.get('output_tokens')}/{usage.get('thinking_tokens')}")
            req = up.requests[-1] if len(up.requests) > before else {}
            before = len(up.requests)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            gen = body.get("generationConfig") or {}
            if entry.google_thinking_config:
                check(f"{label}: the registry's thinking setting arrived upstream",
                      gen.get("thinkingConfig") == entry.google_thinking_config,
                      json.dumps(gen.get("thinkingConfig")))
            check(f"{label}: the path names the project, location and model",
                  str(req.get("path") or "").startswith(
                      f"/v1/projects/{project}/locations/{patched[prov].gcp_location}"
                      f"/publishers/google/models/{entry.api_id}:"),
                  req.get("path") or "nothing arrived")
            headers = req.get("headers") or {}
            check(f"{label}: upstream got the access token and billing project, not the "
                  "run token",
                  headers.get("authorization") == f"Bearer {CANARY_TOKEN}"
                  and headers.get("x-goog-user-project") == project
                  and spec.run_token not in json.dumps(headers))
        logged = (run_dir / "api_traffic.jsonl").read_text()
        check("no access token in the traffic log", CANARY_TOKEN not in logged)
        check("no run token in the traffic log", spec.run_token not in logged)
        env = spec.runtime.subprocess_env()
        google_vars = sorted(k for k in env if k.startswith(
            ("GOOGLE_", "GCLOUD_", "GEMINI_", "CLOUDSDK_")))
        check("the agent process held no Google variable or credential",
              not google_vars and CANARY_TOKEN not in json.dumps(env), ", ".join(google_vars))
    except Exception as e:  # noqa: BLE001
        check(f"the turn ran at all ({type(e).__name__}: {e})", False)
    finally:
        if spec is not None:
            spec.close()
        up.stop()
        P.make_gcp_token_source, P.gcp_credentials_problem = real_source, real_problem
        if previous is None:
            os.environ.pop(project_env, None)
        else:
            os.environ[project_env] = previous
        if not keep:
            shutil.rmtree(run_dir, ignore_errors=True)
    return check.results


def check_openai_route(key: str, registry, providers, out=print,
                       keep: bool = False) -> list[bool]:
    """One chat turn of `key` through an OpenAI-shaped Bedrock route (Chat Completions or
    Responses), against a fixed stream."""
    entry = registry[key]
    prov = entry.provider
    api = providers[prov].api
    responses = api == "openai-responses"
    up = _Upstream(RESPONSES_STREAM if responses else CHAT_COMPLETIONS_STREAM,
                   "text/event-stream", expected_auth=f"Bearer {CANARY_KEY}")
    patched = providers.model_copy(deep=True)
    upstream_path = "/" + patched[prov].upstream.split("://", 1)[1].partition("/")[2]
    patched.providers[prov].upstream = up.base_url + upstream_path.rstrip("/")
    key_env = patched[prov].key_env
    run_dir = Path(tempfile.mkdtemp(prefix=f"aic-route-{key}-"))
    previous = os.environ.get(key_env)
    os.environ[key_env] = CANARY_KEY
    check = _Checks(out)
    spec = None
    out(f"  {key} -> {entry.api_id} via {prov} ({api})")
    try:
        spec = P.resolve_backend("pi", run_dir=run_dir, subject=entry, entries=(entry,),
                                 registry=registry, providers=patched)
        session = spec.session_factory(entry, "chat", "subject")(
            model_api_id=entry.api_id, system_prompt="You are a helpful assistant.",
            cwd=run_dir / "cwd", tools="", timeout_s=120,
        )
        completion = session.send("Say OK.")
        check("the turn completes", completion.stop_reason == "end_turn",
              f"stop_reason={completion.stop_reason} text={completion.text!r}")
        usage = completion.usage
        check("usage is mapped onto the harness counters",
              usage.get("input_tokens") == 12 and usage.get("output_tokens") == 8,
              f"in/out = {usage.get('input_tokens')}/{usage.get('output_tokens')}")
        req = up.requests[-1] if up.requests else {}
        suffix = "/responses" if responses else "/chat/completions"
        check("the proxy forwarded to the route's path",
              str(req.get("path", "")) == upstream_path.rstrip("/") + suffix,
              req.get("path", "nothing arrived"))
        body = req.get("body") if isinstance(req.get("body"), dict) else {}
        check("the request names the model", body.get("model") == entry.api_id,
              str(body.get("model")))
        check("the proxy swapped the run token for the credential",
              (req.get("headers") or {}).get("authorization") == f"Bearer {CANARY_KEY}")
        logged = (run_dir / "api_traffic.jsonl").read_text()
        check("no credential in the traffic log", CANARY_KEY not in logged)
        check("no run token in the traffic log", spec.run_token not in logged)
        check("the agent process held no credential",
              key_env not in spec.runtime.subprocess_env())
    except Exception as e:  # noqa: BLE001
        check(f"the turn ran at all ({type(e).__name__}: {e})", False)
    finally:
        if spec is not None:
            spec.close()
        up.stop()
        if previous is None:
            os.environ.pop(key_env, None)
        else:
            os.environ[key_env] = previous
        if not keep:
            shutil.rmtree(run_dir, ignore_errors=True)
    return check.results


def route_kind(entry, providers) -> str | None:
    p = providers[entry.provider]
    if p.auth_style == P.GCP_ADC:
        return "vertex"
    if not p.upstream.startswith("https://bedrock-runtime."):
        return None
    if p.api == "bedrock-converse-stream":
        return "bedrock"
    if p.api in ("openai-completions", "openai-responses"):
        return "openai"
    return None


def run(models: list[str] | None = None, out=print, keep: bool = False) -> int:
    """Check every model on a Bedrock or Vertex route (or the ones named)."""
    registry = load_model_registry(route="paper")
    providers = load_provider_registry()
    keys = models or [k for k, e in registry.models.items()
                      if route_kind(e, providers) and e.role != "test"]
    results: list[bool] = []
    for key in keys:
        kind = route_kind(registry[key], providers)
        if kind == "bedrock":
            results += check_bedrock(key, registry, providers, out=out, keep=keep)
        elif kind == "vertex":
            results += check_vertex(key, registry, providers, out=out, keep=keep)
        elif kind == "openai":
            results += check_openai_route(key, registry, providers, out=out, keep=keep)
        else:
            out(f"  {key}: not on a Bedrock or Vertex route; skipped")
    out(f"\n{sum(results)}/{len(results)} route checks passed")
    return 0 if results and all(results) else 1
