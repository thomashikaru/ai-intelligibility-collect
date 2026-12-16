"""The base-model transcript frame and its backend."""
import json

import httpx
import pytest

from ai_intelligibility_collect.backends import text_completion as tc
from ai_intelligibility_collect.backends.base import ModelUnavailable
from ai_intelligibility_collect.backends.providers import (
    TEXT_COMPLETIONS_API,
    build_models_json,
)
from ai_intelligibility_collect.config import load_model_registry, load_provider_registry


def test_frame_is_pinned_byte_for_byte():
    assert tc.render_frame([], "Write an essay.\n\nTwo paragraphs.") == (
        "User: Write an essay.\n\nTwo paragraphs.\n\nAssistant:"
    )
    assert tc.render_frame([("hi", "hello there"), ("and?", "more")], "ok") == (
        "User: hi\n\nAssistant: hello there\n\n"
        "User: and?\n\nAssistant: more\n\n"
        "User: ok\n\nAssistant:"
    )
    assert tc.STOP_SEQUENCES == ("\nUser:", " User:", "\nAssistant:")
    assert tc.FRAME_SHA256 == (
        "31cdca9e6a73b4269995dd1a804833a42eb132a259c883bd316913122e43ef3b"
    )


def _session(tmp_path, monkeypatch, replies, **kwargs):
    sent = []

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.append({"url": url, "json": json, "headers": headers})
        r = replies[len(sent) - 1]
        if isinstance(r, int):
            return httpx.Response(r, text="nope")
        return httpx.Response(200, json={
            "id": "cmpl-1", "model": json["model"],
            "choices": [{"text": r[0], "finish_reason": r[1], "stop_reason": r[2]}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })

    monkeypatch.setattr(tc.httpx, "post", fake_post)
    s = tc.TextCompletionSession(
        base_url="http://127.0.0.1:1/selfhost-text", token="run-token",
        provider="selfhost-text", model_api_id="org/base",
        record_path=tmp_path / "text_sessions" / "assistant.jsonl", **kwargs)
    return s, sent


def test_send_builds_the_frame_and_maps_the_three_stops(tmp_path, monkeypatch):
    s, sent = _session(tmp_path, monkeypatch, [
        (" First reply.\n", "stop", "\nUser:"),
        (" Second reply", "stop", None),
        (" Third, cut off", "length", None),
    ], sampling={"temperature": 0.6, "top_p": 0.95})

    c1 = s.send("hello")
    assert c1.text == "First reply." and c1.stop_reason == "end_turn"
    assert c1.raw["frame_stop"] == "user_marker"
    assert sent[0]["url"].endswith("/selfhost-text/completions")
    assert sent[0]["headers"] == {"Authorization": "Bearer run-token"}
    assert sent[0]["json"] == {
        "model": "org/base", "prompt": "User: hello\n\nAssistant:", "max_tokens": 2000,
        "stop": ["\nUser:", " User:", "\nAssistant:"], "temperature": 0.6, "top_p": 0.95,
    }

    c2 = s.send("go on")
    assert c2.raw["frame_stop"] == "end_of_text" and not c2.is_truncated
    assert sent[1]["json"]["prompt"] == (
        "User: hello\n\nAssistant: First reply.\n\nUser: go on\n\nAssistant:")

    c3 = s.send("more")
    assert c3.is_truncated and c3.raw["frame_stop"] == "cap"
    assert c3.usage["input_tokens"] == 11 and c3.usage["output_tokens"] == 7
    assert c3.raw["modelUsage"] == {"org/base": {
        "inputTokens": 11, "outputTokens": 7,
        "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}}

    rows = [json.loads(x) for x in s.record_path.read_text().splitlines()]
    assert [r["id"] for r in rows] == [c1.raw["uuid"], c2.raw["uuid"], c3.raw["uuid"]]
    assert rows[0]["raw_text"] == " First reply.\n"
    dest = s.archive_session(tmp_path / "pi_session_assistant.jsonl")
    assert dest.read_text() == s.record_path.read_text()


def test_no_sampling_is_sent_unless_configured(tmp_path, monkeypatch):
    s, sent = _session(tmp_path, monkeypatch, [(" x", "stop", None)])
    s.send("hello")
    assert set(sent[0]["json"]) == {"model", "prompt", "max_tokens", "stop"}
    assert s.request_config()["system_prompt_sent"] is False


def test_empty_continuation_is_an_error_and_leaves_history_alone(tmp_path, monkeypatch):
    s, sent = _session(tmp_path, monkeypatch, [
        ("\n", "stop", "\nUser:"), (" ok", "stop", "\nUser:")])
    with pytest.raises(tc.EmptyContinuation):
        s.send("hello")
    assert s.send("hello").text == "ok"
    assert sent[1]["json"]["prompt"] == "User: hello\n\nAssistant:"
    assert len(s.record_path.read_text().splitlines()) == 2  # the empty attempt is kept


def test_wrong_model_served_is_not_retryable(tmp_path, monkeypatch):
    s, _ = _session(tmp_path, monkeypatch, [404])
    with pytest.raises(ModelUnavailable):
        s.send("hello")


def test_registry_rows_and_models_json():
    registry, providers = load_model_registry(), load_provider_registry()
    assert providers["selfhost-text"].api == TEXT_COMPLETIONS_API
    base = [m for m in registry.subjects() if m.provider == "selfhost-text"]
    assert {m.key for m in base} == {"llama-3-1-8b-base", "olmo-3-7b-base"}
    assert all(m.completion_config["max_tokens"] == 2000 for m in base)
    # Only the model whose repository includes no sampling settings sends any.
    assert registry["olmo-3-7b-base"].completion_config["sampling"] == {
        "temperature": 0.6, "top_p": 0.95}
    assert "sampling" not in registry["llama-3-1-8b-base"].completion_config

    generated = build_models_json(registry, providers, "http://proxy", "tok")["providers"]
    assert "selfhost-text" not in generated  # not a Pi dialect
    ids = {m["id"]: m for p in ("selfhost-meta", "selfhost-ai2")
           for m in generated[p]["models"]}
    assert set(ids) == {"meta-llama/Llama-3.1-8B-Instruct", "allenai/Olmo-3-7B-Instruct",
                        "allenai/Olmo-3-7B-Think"}
    assert all(m["maxTokens"] == 32000 for m in ids.values())
    assert {k for k, m in ids.items() if m["reasoning"]} == {"allenai/Olmo-3-7B-Think"}


def test_shape_reply_handles_what_base_models_do_after_the_label():
    f = tc.shape_reply
    assert f(" A plain reply.\n", False, False) == ("A plain reply.", "end_of_text", False)
    assert f(" A plain reply.", False, True) == ("A plain reply.", "user_marker", False)
    assert f(" Cut off mid", True, False) == ("Cut off mid", "cap", False)
    # the label written again
    assert f("Assistant: The reply.", False, False) == ("The reply.", "end_of_text", True)
    # a user turn opened at once, with and without the colon
    assert f("User: the question again", False, False)[:2] == ("", "user_marker")
    assert f("User", False, True)[:2] == ("", "user_marker")
    assert f("Assistant:", False, False) == ("", "end_of_text", True)
    # running on into the next turn, in the three forms, even when the cap ended it
    assert f(" One. User: more?\n\nAssistant: Two.", True, False) == ("One.", "user_marker", False)
    assert f(" One.\n\nUser: more?", False, False) == ("One.", "user_marker", False)
    assert f(" One.\nAssistant: Two.", False, False) == ("One.", "user_marker", False)


def test_document_frame_is_pinned_and_takes_one_request(tmp_path, monkeypatch):
    assert tc.render_document_frame("Write a letter.\nSupport it.") == (
        "Write a letter.\nSupport it.\n\nEssay:")
    assert tc.DOCUMENT_STOP_SEQUENCES == ("\nEssay:",)
    s, sent = _session(tmp_path, monkeypatch, [
        (" Dear Principal,\n\nPhones help.\n", "stop", None)], frame="document")
    c = s.send("Write a letter.")
    assert c.text == "Dear Principal,\n\nPhones help." and c.raw["frame_stop"] == "end_of_text"
    assert sent[0]["json"]["prompt"] == "Write a letter.\n\nEssay:"
    assert sent[0]["json"]["stop"] == ["\nEssay:"]
    assert s.request_config()["frame_sha256"] == tc.DOCUMENT_FRAME_SHA256 != tc.FRAME_SHA256
    with pytest.raises(tc.BackendError):
        s.send("again")


def test_shape_document():
    f = tc.shape_document
    assert f(" An essay.\n", False) == ("An essay.", "end_of_text", False)
    assert f("Essay: An essay.", False) == ("An essay.", "end_of_text", True)
    assert f(" One.\n\nEssay: Two.", True) == ("One.", "second_essay", False)
    assert f(" Runs on", True) == ("Runs on", "cap", False)
    assert f("", False) == ("", "end_of_text", False)
