"""Key proxy tests: injection per auth style, run-token checks, logging hygiene, SSE
pass-through and the Bedrock event-stream decoder — against a live local upstream, all on
loopback."""
from __future__ import annotations

import binascii
import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from ai_intelligibility_collect.backends.keyproxy import (
    EVENT_STREAM_CONTENT_TYPE,
    KeyProxy,
    Route,
    decode_event_stream,
)

# A recorded-shape Bedrock ConverseStream response, built by the same framing rules the
# AWS SDK writes and committed as bytes so the decoder is read against something it did
# not just produce.
CONVERSE_FIXTURE = Path(__file__).parent / "fixtures" / "bedrock_converse_stream.bin"

RUN_TOKEN = "aic-test-token"
REAL_KEY = "sk-real-secret-key"


class FakeUpstream:
    """Records what actually arrived upstream and answers JSON or SSE."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                upstream.requests.append({
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body.decode("utf-8", "replace"),
                })
                if self.path.endswith("/eventstream"):
                    payload = CONVERSE_FIXTURE.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", EVENT_STREAM_CONTENT_TYPE)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path.endswith("/sse"):
                    payload = b"data: {\"n\": 1}\n\ndata: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    payload = json.dumps({"ok": True, "echo": self.path}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def upstream():
    up = FakeUpstream()
    yield up
    up.stop()


@pytest.fixture()
def proxy(upstream, tmp_path):
    routes = {
        "openai": Route(name="openai", upstream=f"http://127.0.0.1:{upstream.port}/v1",
                        key=REAL_KEY, auth_style="bearer"),
        "anthropic": Route(name="anthropic", upstream=f"http://127.0.0.1:{upstream.port}",
                           key=REAL_KEY, auth_style="x-api-key"),
        "google": Route(name="google", upstream=f"http://127.0.0.1:{upstream.port}",
                        key=REAL_KEY, auth_style="x-goog-api-key"),
        "nokey": Route(name="nokey", upstream=f"http://127.0.0.1:{upstream.port}",
                       key=None, auth_style="bearer"),
    }
    p = KeyProxy(routes=routes, run_token=RUN_TOKEN, log_path=tmp_path / "api_traffic.jsonl")
    p.start()
    yield p
    p.stop()


def post(proxy, path, token=RUN_TOKEN, style="bearer", body=None):
    headers = {}
    if token is not None:
        if style == "x-api-key":
            headers["x-api-key"] = token
        elif style == "x-goog-api-key":
            headers["x-goog-api-key"] = token
        else:
            headers["authorization"] = f"Bearer {token}"
    return httpx.post(f"{proxy.base_url}{path}", json=body or {"hello": 1},
                      headers=headers, timeout=10)


def read_log(proxy, expect_at_least: int = 1) -> list[dict]:
    """The log line for a successful request is written just after the last response
    byte, so give the handler thread a moment rather than encoding the race into the
    assertions."""
    deadline = time.time() + 5
    while time.time() < deadline:
        if proxy.log_path.exists():
            records = [json.loads(line)
                       for line in proxy.log_path.read_text().splitlines()]
            if len(records) >= expect_at_least:
                return records
        time.sleep(0.02)
    return []


def test_bearer_key_injection(proxy, upstream):
    resp = post(proxy, "/openai/chat/completions")
    assert resp.status_code == 200
    seen = upstream.requests[-1]
    assert seen["path"] == "/v1/chat/completions"
    assert seen["headers"]["authorization"] == f"Bearer {REAL_KEY}"


def test_x_api_key_injection_replaces_the_dummy(proxy, upstream):
    resp = post(proxy, "/anthropic/v1/messages", style="x-api-key")
    assert resp.status_code == 200
    seen = upstream.requests[-1]
    assert seen["headers"]["x-api-key"] == REAL_KEY
    assert RUN_TOKEN not in json.dumps(seen["headers"])


def test_goog_api_key_injection(proxy, upstream):
    resp = post(proxy, "/google/models/gemini:streamGenerateContent",
                style="x-goog-api-key")
    assert resp.status_code == 200
    assert upstream.requests[-1]["headers"]["x-goog-api-key"] == REAL_KEY


def test_wrong_token_is_refused_and_never_forwarded(proxy, upstream):
    before = len(upstream.requests)
    resp = post(proxy, "/openai/chat/completions", token="stolen-token")
    assert resp.status_code == 403
    assert len(upstream.requests) == before


def test_missing_token_is_refused(proxy, upstream):
    resp = post(proxy, "/openai/chat/completions", token=None)
    assert resp.status_code == 403


def test_unknown_route_is_404(proxy):
    resp = post(proxy, "/mystery/endpoint")
    assert resp.status_code == 404


def test_keyless_route_forwards_without_auth_header(proxy, upstream):
    resp = post(proxy, "/nokey/v1/chat")
    assert resp.status_code == 200
    assert "authorization" not in upstream.requests[-1]["headers"]


def test_traffic_is_logged_with_auth_stripped(proxy, upstream):
    post(proxy, "/openai/chat/completions", body={"model": "gpt-test", "messages": []})
    records = read_log(proxy)
    assert records, "nothing logged"
    rec = records[-1]
    assert rec["provider"] == "openai"
    assert rec["path"] == "/chat/completions"
    assert rec["status"] == 200
    assert rec["request_body"]["model"] == "gpt-test"
    assert rec["response_body"]["ok"] is True

    # Neither the real key nor the run token may appear anywhere in the log.
    raw = proxy.log_path.read_text()
    assert REAL_KEY not in raw
    assert RUN_TOKEN not in raw
    assert "authorization" not in {k.lower() for k in rec["request_headers"]}


def test_sse_stream_passes_through_and_is_logged(proxy, upstream):
    with httpx.stream("POST", f"{proxy.base_url}/openai/sse",
                      headers={"authorization": f"Bearer {RUN_TOKEN}"},
                      json={}, timeout=10) as resp:
        assert resp.status_code == 200
        body = b"".join(resp.iter_raw()).decode()
    assert "data: {\"n\": 1}" in body
    assert "[DONE]" in body

    rec = read_log(proxy)[-1]
    assert "[DONE]" in rec["response_body"]


def test_dead_upstream_becomes_502_and_is_logged(tmp_path):
    p = KeyProxy(
        routes={"dead": Route(name="dead", upstream="http://127.0.0.1:1",
                              key="k", auth_style="bearer")},
        run_token=RUN_TOKEN, log_path=tmp_path / "log.jsonl",
    )
    p.start()
    try:
        resp = post(p, "/dead/x")
        assert resp.status_code == 502
        rec = read_log(p)[-1]
        assert rec["status"] is None and "error" in rec
    finally:
        p.stop()


def test_concurrent_requests_do_not_interleave_log_lines(proxy, upstream):
    threads = [threading.Thread(target=post, args=(proxy, "/openai/chat"))
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    records = read_log(proxy, expect_at_least=8)
    assert len(records) == 8  # every line parsed -> no torn writes


# ---------------------------------------------------------------- event-stream decoder
#
# Bedrock's Converse route answers in AWS binary framing rather than SSE. The proxy
# passes it through untouched; only the traffic log needs to read it.

def _encode_frame(event_type: str, payload: dict) -> bytes:
    """The AWS event-stream framing, written out here so the decoder is tested against an
    independent encoder rather than against itself."""
    headers = b""
    for name, value in ((":event-type", event_type),
                        (":content-type", "application/json"),
                        (":message-type", "event")):
        nb, vb = name.encode(), value.encode()
        headers += bytes([len(nb)]) + nb + b"\x07" + struct.pack(">H", len(vb)) + vb
    body = json.dumps(payload, separators=(",", ":")).encode()
    total = 8 + 4 + len(headers) + len(body) + 4
    prelude = struct.pack(">II", total, len(headers))
    message = prelude + struct.pack(">I", binascii.crc32(prelude) & 0xFFFFFFFF) + headers + body
    return message + struct.pack(">I", binascii.crc32(message) & 0xFFFFFFFF)


def test_the_decoder_reads_a_recorded_converse_response():
    frames = decode_event_stream(CONVERSE_FIXTURE.read_bytes())
    assert [f["headers"][":event-type"] for f in frames] == [
        "messageStart", "contentBlockDelta", "contentBlockStop", "contentBlockDelta",
        "contentBlockDelta", "contentBlockStop", "messageStop", "metadata",
    ]
    # Payloads come back as JSON, which is the point: a provenance record of a Converse
    # turn has to be readable as the turn it was.
    assert frames[0]["payload"] == {"role": "assistant"}
    assert frames[3]["payload"]["delta"]["text"] == "OK"
    assert frames[-2]["payload"]["stopReason"] == "end_turn"
    usage = frames[-1]["payload"]["usage"]
    assert usage["inputTokens"] == 731 and usage["cacheWriteInputTokens"] == 1088
    # Every frame carries its own content type in the headers, decoded as a string.
    assert {f["headers"][":content-type"] for f in frames} == {"application/json"}


def test_the_decoder_round_trips_every_header_value_type():
    """Bedrock only sends strings today. Decoding the numeric and uuid types too keeps
    this a reader of the format rather than of one service's current use of it."""
    name = b"\x04kind"
    headers = (
        name + b"\x00"                                        # bool true
        + b"\x05count" + b"\x04" + struct.pack(">i", -7)     # integer
        + b"\x02at" + b"\x08" + struct.pack(">q", 1_700_000_000_000)  # timestamp
        + b"\x02id" + b"\x09" + bytes(range(16))             # uuid
    )
    body = b'{"ok":true}'
    total = 8 + 4 + len(headers) + len(body) + 4
    prelude = struct.pack(">II", total, len(headers))
    message = prelude + struct.pack(">I", binascii.crc32(prelude) & 0xFFFFFFFF) + headers + body
    raw = message + struct.pack(">I", binascii.crc32(message) & 0xFFFFFFFF)

    frames = decode_event_stream(raw)
    assert frames[0]["headers"] == {
        "kind": True, "count": -7, "at": 1_700_000_000_000,
        "id": "000102030405060708090a0b0c0d0e0f",
    }
    assert frames[0]["payload"] == {"ok": True}


def test_a_stream_cut_off_mid_frame_keeps_the_frames_it_has():
    """The shape a killed turn leaves behind. A partial episode is exactly when the log
    matters most, so the whole frames are kept and the remainder is marked."""
    whole = _encode_frame("messageStart", {"role": "assistant"})
    partial = _encode_frame("contentBlockDelta", {"delta": {"text": "hal"}})[:20]
    frames = decode_event_stream(whole + partial)
    assert frames[0]["payload"] == {"role": "assistant"}
    assert frames[-1] == {"_truncated": True, "trailing_bytes": 20}


def test_bytes_that_are_not_an_event_stream_decode_to_nothing():
    """So the caller can fall back to ordinary JSON logging — a Bedrock error body is
    plain JSON on the same route."""
    assert decode_event_stream(b'{"message":"Throttling error"}') is None
    assert decode_event_stream(b"") is None
    assert decode_event_stream(b"\x00\x00\x00") is None


def test_a_corrupt_frame_stops_the_walk_rather_than_inventing_offsets():
    good = _encode_frame("messageStart", {"role": "assistant"})
    bad = bytearray(_encode_frame("messageStop", {"stopReason": "end_turn"}))
    bad[-1] ^= 0xFF  # break the message CRC
    frames = decode_event_stream(good + bytes(bad))
    assert frames[0]["payload"] == {"role": "assistant"}
    assert frames[-1] == {"_crc_error": "message"}


def test_an_event_stream_response_passes_through_intact_and_is_logged_decoded(proxy):
    """Both halves of the contract: the client gets the bytes AWS sent, byte for byte,
    and the log gets something a person can read."""
    expected = CONVERSE_FIXTURE.read_bytes()
    resp = post(proxy, "/openai/model/us.anthropic.claude-sonnet-5/eventstream")

    assert resp.status_code == 200
    assert resp.content == expected, "the response body must not be rewritten"

    record = read_log(proxy)[-1]
    body = record["response_body"]
    assert body["_event_stream"] is True
    assert [f["headers"][":event-type"] for f in body["frames"]][:2] == [
        "messageStart", "contentBlockDelta"]
    assert body["frames"][-1]["payload"]["usage"]["inputTokens"] == 731
    # The whole record still has to survive being written as one JSON line.
    assert json.loads(json.dumps(record))["response_body"]["_event_stream"] is True
