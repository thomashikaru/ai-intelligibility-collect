"""The stub model: an OpenAI-compatible server for $0 rehearsals and tests."""
from __future__ import annotations

import json

import httpx

from ai_intelligibility_collect.stub import StubServer, respond


def _sse_text(body: str) -> str:
    out = []
    for line in body.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            for choice in json.loads(line[6:]).get("choices", []):
                out.append((choice.get("delta") or {}).get("content") or "")
    return "".join(out)


def test_chat_completions_stream_text():
    with StubServer(port=0, record=True) as stub:
        resp = httpx.post(f"http://127.0.0.1:{stub.port}/v1/chat/completions", json={
            "model": "stub", "stream": True,
            "messages": [{"role": "user", "content": "Tell me about rivers."}]}, timeout=5)
        assert resp.status_code == 200
        assert _sse_text(resp.text).strip()
        assert len(stub.requests) == 1


def test_text_completions_for_the_base_model_path():
    with StubServer(port=0) as stub:
        resp = httpx.post(f"http://127.0.0.1:{stub.port}/v1/completions",
                          json={"model": "stub-base", "prompt": "Once upon a time",
                                "max_tokens": 50}, timeout=5)
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["text"].strip()


def test_as_an_agent_it_calls_the_tools_it_was_offered():
    tools = [{"type": "function", "function": {"name": n, "parameters": {}}}
             for n in ("read", "bash", "edit", "write")]
    text, calls = respond({"messages": [{"role": "user", "content": "Fix the failing test."}],
                           "tools": tools})
    assert calls and {c["function"]["name"] for c in calls} <= {"read", "bash", "edit", "write"}


def test_it_never_listens_beyond_loopback():
    with StubServer(port=0) as stub:
        assert stub._server.server_address[0] == "127.0.0.1"
