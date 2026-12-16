"""`aic export`: runs to replies rows and OpenAI-shaped conversations."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from ai_intelligibility_collect.export import (
    export_runs,
    strip_leaked_reasoning,
    write_export,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    for name, sub in (("example_chat_run", "chat"), ("example_code_run", "code")):
        shutil.copytree(FIXTURES / name, root / sub / name)
    return root


def test_one_row_per_turn_final_reply(runs):
    result = export_runs(runs)
    assert not result.issues and not result.skipped
    metas = [json.loads(p.read_text()) for p in runs.rglob("meta.json")]
    assert len(result.replies) == sum(m["assistant_turns"] for m in metas)
    row = result.replies[0]
    assert row["id"].startswith(row["run_id"] + ":")
    assert row["text"].strip()
    for col in ("setting", "model_key", "seed_id", "turn_idx", "n_turns_in_run",
                "frac_of_turns", "track", "harness_version"):
        assert col in row, col


def test_the_ids_are_unique(runs):
    ids = [r["id"] for r in export_runs(runs).replies]
    assert len(ids) == len(set(ids))


def test_conversations_alternate_and_carry_tool_calls(runs):
    convs = {c["setting"]: c for c in export_runs(runs).conversations}
    chat = convs["chat"]["messages"]
    assert chat[0]["role"] == "user"
    assert {m["role"] for m in chat} == {"user", "assistant"}
    code = convs["code"]["messages"]
    calls = [m for m in code if m.get("tool_calls")]
    assert calls, "the code run made tool calls"
    json.loads(calls[0]["tool_calls"][0]["function"]["arguments"])
    results = [m for m in code if m["role"] == "tool"]
    assert results and results[0]["tool_call_id"] == calls[0]["tool_calls"][0]["id"]


def test_unfinished_runs_are_skipped_and_named(runs):
    meta_path = next(runs.rglob("meta.json"))
    meta = json.loads(meta_path.read_text())
    meta["status"] = "error"
    meta_path.write_text(json.dumps(meta))
    result = export_runs(runs)
    assert result.skipped == [{"run_id": meta["run_id"], "reason": "status=error"}]


@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
def test_the_replies_file_round_trips(runs, tmp_path, suffix):
    result = export_runs(runs)
    out = write_export(result, tmp_path / f"replies{suffix}")
    if suffix == ".csv":
        with out.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["text"] for r in rows] == [r["text"] for r in result.replies]


def test_the_chat_format_is_json_lines_only(runs, tmp_path):
    result = export_runs(runs)
    out = write_export(result, tmp_path / "chat.jsonl", fmt="chat")
    assert len(out.read_text().splitlines()) == len(result.conversations)
    with pytest.raises(ValueError):
        write_export(result, tmp_path / "chat.csv", fmt="chat")


def test_a_leaked_reasoning_block_is_cut():
    """The shape seen in the data: a heading, a numbered plan, and the answer glued onto
    the plan's last line."""
    text = ("Thinking Process:\n\n1. Greet the user.\n   * keep it short\n"
            "2. Answer the question.Oh, the answer is four.\nAnything else?")
    cleaned, n = strip_leaked_reasoning(text)
    assert cleaned == "Oh, the answer is four.\nAnything else?"
    assert n == 14  # "Thinking Process:" through "question."


def test_a_reply_without_that_shape_is_left_alone():
    for text in ("No reasoning here.", "Thinking Process:\n1. a plan with no answer"):
        assert strip_leaked_reasoning(text) == (text, 0)
