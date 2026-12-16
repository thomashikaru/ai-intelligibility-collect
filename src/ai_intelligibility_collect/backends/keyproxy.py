"""Local key-injecting logging proxy — every Pi API call goes through here.

Why it exists: in the code setting the agent's
shell inherits Pi's environment, so the Pi process must hold no secrets. The generated
models.json therefore points every provider at `http://127.0.0.1:<port>/<provider>`
with a per-run dummy token as its API key. This proxy

* checks the incoming request carries the current run's token (anything else is 403 —
  a sandboxed agent that reaches loopback still cannot relay to the vendors without it),
* strips the dummy auth, injects the real key from the provider's env var
  (`data/registry/providers.yaml: key_env`) in the vendor's own header style,
* streams the response back as it arrives (SSE pass-through, and byte-for-byte
  pass-through for Bedrock's binary event-stream), and
* appends one JSON line per exchange to `<rundir>/api_traffic.jsonl`, with auth
  stripped from both directions — the provenance record for every API call.

The Bedrock Converse route answers in AWS's binary
`application/vnd.amazon.eventstream` framing rather than SSE. Nothing about the proxying
changes — the bytes go through untouched — but a log full of base64-looking noise is not
a provenance record, so `decode_event_stream` unpacks those frames into JSON for the log
only. It is a reader, never part of the response path.

Vertex AI has no static key. A route with
`auth_style="gcp-adc"` holds a `GcpAdcToken`, which mints one-hour access tokens from
your Google application-default credentials and refreshes them before they lapse,
and the route also supplies the billing project header and the project/location part of
the request path. Pi still sees only the run token, sent as `x-goog-api-key`.

One `KeyProxy` instance serves one run and is stopped when the run's sessions are
archived. Ports are ephemeral; the generated models.json bakes the bound port in.
"""
from __future__ import annotations

import binascii
import json
import re
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

# Auth (either direction) never reaches the log or the upstream verbatim; hop-by-hop
# headers are re-derived by httpx / the client.
AUTH_HEADERS = ("authorization", "x-api-key", "x-goog-api-key")
DROPPED_REQUEST_HEADERS = AUTH_HEADERS + (
    "host", "content-length", "connection", "accept-encoding", "keep-alive",
    "transfer-encoding",
)
DROPPED_RESPONSE_HEADERS = (
    "content-length", "transfer-encoding", "connection", "content-encoding",
    "keep-alive",
)

# Full bodies are the point of the log, but a response that does not stop should not be
# able to fill the disk; 5 MB is far above any observed turn.
LOG_BODY_LIMIT = 5_000_000

UPSTREAM_TIMEOUT_S = 600.0


GCP_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)


class CredentialError(RuntimeError):
    """The proxy could not produce an upstream credential (a Google token refresh failed).
    Answered to the client as a 503 and logged; the harness treats it like any other
    backend error, so the cell retries rather than failing silently."""


class GcpAdcToken:
    """Access tokens from Google application-default credentials, refreshed on demand.

    The credentials are loaded once, on first use, by `google.auth.default()` — normally
    `~/.config/gcloud/application_default_credentials.json`, written by `gcloud auth
    application-default login`. google-auth's `valid` turns false a few minutes before
    the hour-long token expires, so a token handed out here always has minutes to run.
    Thread-safe: Pi can have several streams open at once.

    `loader` exists for tests and the loopback rehearsal; it returns a credentials object
    with google-auth's `valid` / `token` / `refresh(request)` interface.
    """

    def __init__(self, project: str | None = None,
                 loader: Callable[[], object] | None = None) -> None:
        self.project = project
        self._loader = loader
        self._creds = None
        self._lock = threading.Lock()
        self.refreshes = 0

    def _load(self):
        if self._loader is not None:
            return self._loader()
        import google.auth
        creds, _ = google.auth.default(scopes=list(GCP_SCOPES), quota_project_id=self.project)
        return creds

    @property
    def last_token(self) -> str | None:
        """The most recent token handed out, without refreshing — for leak checks."""
        return getattr(self._creds, "token", None) if self._creds is not None else None

    def __call__(self) -> str:
        with self._lock:
            try:
                if self._creds is None:
                    self._creds = self._load()
                if not self._creds.valid:
                    from google.auth.transport.requests import Request
                    self._creds.refresh(Request())
                    self.refreshes += 1
                token = self._creds.token
            except Exception as e:  # noqa: BLE001 - any failure here is "no credential"
                raise CredentialError(
                    f"Google credential refresh failed ({type(e).__name__}: {e}); "
                    f"if the login has lapsed, run `gcloud auth application-default login`"
                ) from e
            if not token:
                raise CredentialError("Google credentials produced no access token")
            return token


# A Vertex model path without the project/location prefix, as Google's SDK builds it when
# it is given an API key: `[v1/]publishers/google/models/<id>:<method>`.
_VERTEX_BARE_PATH = re.compile(r"^(?:(v1(?:beta1)?)/)?(publishers/.*)$")
# Vertex (`publishers/google/models/<id>:`) and the Gemini API (`models/<id>:`).
_GOOGLE_MODEL_IN_PATH = re.compile(r"(?:publishers/google/)?models/([^/:?]+):")


@dataclass(frozen=True)
class Route:
    """One provider behind the proxy: `/name/...` forwards to `upstream/...`."""

    name: str
    upstream: str  # no trailing slash
    key: str | None
    auth_style: str  # "bearer" | "x-api-key" | "x-goog-api-key" | "gcp-adc"
    # gcp-adc only: where access tokens come from, and the project/location that go
    # into the billing header and the request path.
    token_source: Callable[[], str] | None = None
    gcp_project: str | None = None
    gcp_location: str | None = None
    # Vertex only: model id -> the thinkingConfig to send in place of Pi's.
    thinking_overrides: dict[str, dict] = field(default_factory=dict)

    def rewrite_request(self, rest: str, body: bytes) -> tuple[bytes, dict | None]:
        """Apply this route's thinking override, if any, to one request body.

        Returns the body to send and a record of the change for the traffic log (None
        when nothing changed). Only `generationConfig.thinkingConfig` of a model named in
        `thinking_overrides` is ever touched; any other request passes through byte for
        byte."""
        if not self.thinking_overrides or not body:
            return body, None
        m = _GOOGLE_MODEL_IN_PATH.search(rest)
        if m is None or m.group(1) not in self.thinking_overrides:
            return body, None
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return body, None
        gen = payload.get("generationConfig") if isinstance(payload, dict) else None
        if not isinstance(gen, dict) or "thinkingConfig" not in gen:
            return body, None
        original = gen["thinkingConfig"]
        replacement = self.thinking_overrides[m.group(1)]
        if original == replacement:
            return body, None
        gen["thinkingConfig"] = replacement
        return (json.dumps(payload).encode("utf-8"),
                {"field": "generationConfig.thinkingConfig", "model": m.group(1),
                 "original": original, "sent": replacement,
                 "reason": "the model's registry google_thinking_config"})

    def auth_headers(self) -> dict[str, str]:
        if self.auth_style == "gcp-adc":
            if self.token_source is None:
                return {}
            headers = {"authorization": f"Bearer {self.token_source()}"}
            if self.gcp_project:
                headers["x-goog-user-project"] = self.gcp_project
            return headers
        if self.key is None:
            return {}
        if self.auth_style == "x-api-key":
            return {"x-api-key": self.key}
        if self.auth_style == "x-goog-api-key":
            return {"x-goog-api-key": self.key}
        return {"authorization": f"Bearer {self.key}"}

    def upstream_path(self, rest: str) -> str:
        """The path to request upstream for the part of the URL after `/<name>/`.

        Unchanged for every route but Vertex. There, a path that already names a project
        passes through; a bare `publishers/...` path (what the SDK builds in API-key mode)
        gets `v1/projects/<project>/locations/<location>/` put in front, keeping any API
        version the client asked for."""
        if self.auth_style != "gcp-adc" or not (self.gcp_project and self.gcp_location):
            return rest
        m = _VERTEX_BARE_PATH.match(rest)
        if m is None:
            return rest
        version = m.group(1) or "v1"
        return (f"{version}/projects/{self.gcp_project}/locations/{self.gcp_location}/"
                f"{m.group(2)}")


def _utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# --- AWS binary event-stream (Bedrock Converse) ------------------------------------------

EVENT_STREAM_CONTENT_TYPE = "application/vnd.amazon.eventstream"

# One frame: an 8-byte prelude (total length, headers length) + its CRC32, then the
# headers, then the payload, then a CRC32 over everything before it.
_PRELUDE_BYTES = 8
_FRAME_OVERHEAD = _PRELUDE_BYTES + 4 + 4  # prelude + prelude CRC + message CRC

# Fixed-width header value types, per the AWS event-stream spec: byte, short, integer,
# long, timestamp, uuid. Types 0/1 are the value (bool true/false) and 6/7 (byte array,
# string) carry a 2-byte length prefix, so neither appears here.
_HEADER_FIXED_SIZES = {2: 1, 3: 2, 4: 4, 5: 8, 8: 8, 9: 16}


def _crc32(data: bytes) -> int:
    return binascii.crc32(data) & 0xFFFFFFFF


def _decode_headers(raw: bytes) -> dict[str, object]:
    """Unpack one frame's header block. Bedrock uses `:event-type`, `:message-type` and
    `:content-type`; the numeric and uuid types are decoded too so the reader is a
    reader of the format rather than of one service's use of it."""
    out: dict[str, object] = {}
    i = 0
    while i < len(raw):
        name_len = raw[i]
        i += 1
        name = raw[i:i + name_len].decode("utf-8", "replace")
        i += name_len
        vtype = raw[i]
        i += 1
        if vtype in (0, 1):
            value: object = vtype == 0
        elif vtype in _HEADER_FIXED_SIZES:
            size = _HEADER_FIXED_SIZES[vtype]
            chunk = raw[i:i + size]
            i += size
            if vtype == 9:
                value = chunk.hex()
            else:
                value = int.from_bytes(chunk, "big", signed=True)
        elif vtype in (6, 7):
            (size,) = struct.unpack_from(">H", raw, i)
            i += 2
            chunk = raw[i:i + size]
            i += size
            value = chunk.decode("utf-8", "replace") if vtype == 7 else chunk.hex()
        else:
            raise ValueError(f"unknown event-stream header type {vtype}")
        out[name] = value
    return out


def decode_event_stream(raw: bytes) -> list[dict] | None:
    """AWS event-stream bytes -> one dict per frame, for the traffic log.

    Returns None when `raw` is not event-stream framing at all (a JSON error body, say),
    so the caller can fall back to its ordinary logging. A stream that starts well and
    then stops mid-frame — the shape a killed turn leaves — decodes the whole frames it
    has and appends a `_truncated` marker rather than discarding them: a partial episode
    is exactly when the log matters most. Truncation is only ever claimed after at least
    one frame has decoded, since a short body with no valid frame in it is indistinguish-
    able from any other non-event-stream bytes.

    Both CRCs are checked. A frame that fails one is recorded as `_crc_error` and the
    walk stops there, because a bad length field means every offset after it is fiction.
    """
    frames: list[dict] = []
    offset = 0
    total = len(raw)
    while offset < total:
        if total - offset < _FRAME_OVERHEAD:
            # Too short to be a frame. Only a *trailing* remainder is a truncation; a
            # body this short from the start is simply not event-stream bytes, and
            # claiming otherwise would hide a JSON error body behind a decode marker.
            if not frames:
                return None
            frames.append({"_truncated": True, "trailing_bytes": total - offset})
            break
        prelude = raw[offset:offset + _PRELUDE_BYTES]
        total_len, headers_len = struct.unpack(">II", prelude)
        (prelude_crc,) = struct.unpack_from(">I", raw, offset + _PRELUDE_BYTES)
        if _crc32(prelude) != prelude_crc:
            return None if not frames else frames + [{"_crc_error": "prelude"}]
        if total_len < _FRAME_OVERHEAD + headers_len:
            return None if not frames else frames + [{"_crc_error": "length"}]
        if total - offset < total_len:
            if not frames:
                return None
            frames.append({"_truncated": True, "trailing_bytes": total - offset})
            break
        message = raw[offset:offset + total_len]
        (message_crc,) = struct.unpack_from(">I", message, total_len - 4)
        if _crc32(message[:total_len - 4]) != message_crc:
            frames.append({"_crc_error": "message"})
            break

        headers_start = _PRELUDE_BYTES + 4
        headers_end = headers_start + headers_len
        try:
            headers = _decode_headers(message[headers_start:headers_end])
        except (ValueError, IndexError, struct.error):
            return None if not frames else frames + [{"_crc_error": "headers"}]
        payload = message[headers_end:total_len - 4]
        try:
            body: object = json.loads(payload) if payload else None
        except (ValueError, UnicodeDecodeError):
            body = payload.decode("utf-8", "replace")
        frames.append({"headers": headers, "payload": body})
        offset += total_len

    return frames or None

def _body_for_log(raw: bytes, content_type: str | None = None) -> object:
    """Decoded JSON when the body is JSON, decoded frames when it is an AWS event
    stream, else text, else a size marker."""
    if not raw:
        return None
    if len(raw) > LOG_BODY_LIMIT:
        return {"_truncated": True, "bytes": len(raw)}
    if content_type and EVENT_STREAM_CONTENT_TYPE in content_type.lower():
        frames = decode_event_stream(raw)
        if frames is not None:
            return {"_event_stream": True, "frames": frames}
        return {"_binary": True, "bytes": len(raw)}
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        pass
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"_binary": True, "bytes": len(raw)}


@dataclass
class KeyProxy:
    routes: dict[str, Route]
    run_token: str
    log_path: Path

    _server: ThreadingHTTPServer | None = field(default=None, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _client: httpx.Client | None = field(default=None, repr=False)
    _log_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> int:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            # HTTP/1.0: the body ends when the connection closes, so streamed responses
            # need no chunked framing.
            protocol_version = "HTTP/1.0"

            def log_message(self, *args) -> None:  # stdlib default prints to stderr
                pass

            def _handle(self) -> None:
                proxy._proxy_request(self)

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _handle

        class Server(ThreadingHTTPServer):
            # macOS RSTs connections beyond the accept backlog (default 5); Pi can open
            # several streams at once, so give the listener headroom.
            request_queue_size = 64

        self._server = Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._client = httpx.Client(timeout=UPSTREAM_TIMEOUT_S)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._client is not None:
            self._client.close()
            self._client = None

    # -- internals ----------------------------------------------------------------------

    def _token_ok(self, handler: BaseHTTPRequestHandler) -> bool:
        presented = []
        for name in AUTH_HEADERS:
            value = handler.headers.get(name)
            if value:
                presented.append(value.removeprefix("Bearer ").strip())
        return self.run_token in presented

    def _refuse(self, handler, status: int, message: str) -> None:
        body = json.dumps({"error": {"type": "proxy_refused", "message": message}}).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _proxy_request(self, handler: BaseHTTPRequestHandler) -> None:
        started = time.monotonic()
        path = handler.path
        segments = path.lstrip("/").split("/", 1)
        route = self.routes.get(segments[0]) if segments else None

        if route is None:
            self._refuse(handler, 404, f"no route for {path!r}")
            return
        if not self._token_ok(handler):
            # Do not name the expected token; the refusal itself is the point.
            self._refuse(handler, 403, "missing or wrong run token")
            return

        rest = route.upstream_path(segments[1] if len(segments) > 1 else "")
        upstream_url = route.upstream.rstrip("/") + ("/" + rest if rest else "")

        length = int(handler.headers.get("Content-Length") or 0)
        request_body = handler.rfile.read(length) if length else b""

        fwd_headers = {
            k: v for k, v in handler.headers.items()
            if k.lower() not in DROPPED_REQUEST_HEADERS
        }
        record = {
            "timestamp": _utcnow(),
            "provider": route.name,
            "method": handler.command,
            "path": "/" + rest,
            "request_headers": {
                k: v for k, v in handler.headers.items() if k.lower() not in AUTH_HEADERS
            },
            "request_body": _body_for_log(request_body),
        }

        request_body, rewrite = route.rewrite_request(rest, request_body)
        if rewrite is not None:
            # `request_body` above stays what Pi sent; this says what went upstream.
            record["request_rewrite"] = rewrite

        try:
            fwd_headers.update(route.auth_headers())
        except CredentialError as e:
            record["status"] = None
            record["error"] = f"CredentialError: {e}"
            record["duration_ms"] = int((time.monotonic() - started) * 1000)
            self._append_log(record)
            self._refuse(handler, 503, str(e))
            return
        fwd_headers["accept-encoding"] = "identity"  # log plaintext, stream unmodified

        response_chunks: list[bytes] = []
        response_content_type: str | None = None
        try:
            with self._client.stream(
                handler.command, upstream_url, content=request_body or None,
                headers=fwd_headers,
            ) as upstream:
                # Captured before the body is read: a stream that dies mid-frame still
                # has to be logged as the event stream it was.
                response_content_type = upstream.headers.get("content-type")
                handler.send_response(upstream.status_code)
                for k, v in upstream.headers.items():
                    if k.lower() not in DROPPED_RESPONSE_HEADERS:
                        handler.send_header(k, v)
                handler.end_headers()
                for chunk in upstream.iter_raw():
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
                    response_chunks.append(chunk)
                record["status"] = upstream.status_code
                record["response_headers"] = {
                    k: v for k, v in upstream.headers.items()
                    if k.lower() not in AUTH_HEADERS
                }
        except (httpx.HTTPError, OSError) as e:
            record["status"] = None
            record["error"] = f"{type(e).__name__}: {e}"
            # Log before answering: the record must exist by the time the client sees
            # the failure, and a caller that dies on this error must not lose it.
            record["response_body"] = _body_for_log(b"".join(response_chunks),
                                                    response_content_type)
            record["duration_ms"] = int((time.monotonic() - started) * 1000)
            self._append_log(record)
            try:
                self._refuse(handler, 502, f"upstream error: {type(e).__name__}: {e}")
            except OSError:
                pass  # client already gone
            return
        record["response_body"] = _body_for_log(b"".join(response_chunks),
                                                response_content_type)
        record["duration_ms"] = int((time.monotonic() - started) * 1000)
        self._append_log(record)

    def _append_log(self, record: dict) -> None:
        with self._log_lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
