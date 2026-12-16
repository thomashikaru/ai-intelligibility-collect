"""`aic render`: the human-readable view of a run directory.

Rendered over the two fixture runs (no session logs, so no thinking) plus a
synthetic run that exercises the parts a real transcript can break: backticks inside
tool output, headings inside assistant prose, a turn that ends on a tool call, a
retired-attempt directory name, and a session log carrying thinking text.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_intelligibility_collect import render

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def rt():
    return render


def _row(idx, turn, role, event_type, text, **extra):
    base = dict(idx=idx, turn_idx=turn, role=role, event_type=event_type, text=text,
                is_turn_final=False, output_tokens=None, cum_output_tokens=None,
                stop_reason=None, timestamp="2026-08-24T17:29:55Z", raw_ref=None,
                input_tokens=None, cache_creation_input_tokens=None,
                cache_read_input_tokens=None, thinking_tokens=None, duration_ms=None)
    base.update(extra)
    return base


def _write_run(root: Path, name: str, rows: list[dict], meta: dict, session: list[dict] | None = None) -> Path:
    rdir = root / "code" / "m" / "s" / name
    rdir.mkdir(parents=True)
    (rdir / "meta.json").write_text(json.dumps(meta))
    (rdir / "transcript.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if session is not None:
        (rdir / "cli_session.jsonl").write_text("".join(json.dumps(r) + "\n" for r in session))
    return rdir


META = {
    "run_id": "code-m-s-r1", "setting": "code", "model_key": "m", "model_api_id": "claude-m",
    "model_reported": "claude-m", "human_sim_api_id": "claude-h", "seed_id": "s", "rep": 1,
    "status": "complete", "stop_cause": "turn_cap", "assistant_turns": 2,
    "total_output_tokens": 300, "usage_totals": {"assistant": {"thinking_tokens": 40}, "tool_calls": 2},
    "usd_estimate": 1.5, "started_at": "2026-08-24T17:24:17Z", "finished_at": "2026-08-24T17:39:20Z",
    "harness_version": "abc", "request_config": {"human_sim": {"persona": "the owner"}},
    "error": None, "backend": "pi", "auth_mode": "api_key", "track": "paper",
    "cli_version": "2.1",
}


@pytest.fixture
def synthetic_run(tmp_path):
    rows = [
        _row(0, 1, "human_sim", "message", "please look at ```weird``` thing\n# not a heading"),
        _row(1, 1, "assistant", "message", "## Plan\n\nLooking.", raw_ref="cli_session.jsonl#u-text1"),
        _row(2, 1, "assistant", "tool_use", 'Bash {"command": "cat f.md", "description": "read"}',
             raw_ref="cli_session.jsonl#u-use1"),
        _row(3, 1, "assistant", "tool_result", "```python\nx = 1\n```\n````\nfour\n````",
             raw_ref="cli_session.jsonl#u-res1", output_tokens=100, thinking_tokens=20,
             duration_ms=5000, stop_reason="end_turn", cache_read_input_tokens=1000),
        _row(4, 1, "system_event", "note", "turn 1 ended on a tool call, so it has no turn-final reply (1 tool calls this turn)"),
        _row(5, 2, "human_sim", "message", "and?", output_tokens=7),
        _row(6, 2, "assistant", "tool_use", "Read {\"file_path\": \"/tmp/x.py\"}", raw_ref="cli_session.jsonl#u-use2"),
        _row(7, 2, "assistant", "tool_result", "File does not exist", raw_ref="cli_session.jsonl#u-res2"),
        _row(8, 2, "assistant", "message", "Done | with a pipe.", is_turn_final=True,
             raw_ref="cli_session.jsonl#u-text2", output_tokens=200, thinking_tokens=20,
             duration_ms=125000),
    ]
    session = [
        {"type": "assistant", "uuid": "u-think1", "isSidechain": False,
         "message": {"content": [{"type": "thinking", "thinking": "I should read the file first.", "signature": "x"}]}},
        {"type": "assistant", "uuid": "u-text1", "isSidechain": False,
         "message": {"content": [{"type": "text", "text": "## Plan\n\nLooking."}]}},
        {"type": "assistant", "uuid": "u-use1", "isSidechain": False,
         "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                                  "input": {"command": "cat f.md", "description": "read"}}]}},
        {"type": "user", "uuid": "u-res1", "isSidechain": False,
         "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "FULL " * 600}]}},
        # signature-only thinking, as opus-4-8 / fable-5 log it
        {"type": "assistant", "uuid": "u-think2", "isSidechain": False,
         "message": {"content": [{"type": "thinking", "thinking": "", "signature": "y"}]}},
        {"type": "assistant", "uuid": "u-use2", "isSidechain": False,
         "message": {"content": [{"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "/tmp/x.py"}}]}},
        {"type": "user", "uuid": "u-res2", "isSidechain": False,
         "message": {"content": [{"type": "tool_result", "tool_use_id": "t2", "content": "File does not exist", "is_error": True}]}},
        {"type": "assistant", "uuid": "u-text2", "isSidechain": False,
         "message": {"content": [{"type": "text", "text": "Done | with a pipe."}]}},
    ]
    return _write_run(tmp_path, "r1", rows, META, session)


def test_fixture_runs_render_and_index(rt, tmp_path):
    out = tmp_path / "out"
    rc = rt.main([str(FIXTURES / "example_chat_run"), str(FIXTURES / "example_code_run"), "--out", str(out)])
    assert rc == 0
    chat = (out / "chat-stub-t01-r1.md").read_text()
    code = (out / "code-stub-toy-r1.md").read_text()
    assert chat.startswith("# chat-stub-t01-r1\n")
    assert "## Turn 1" in chat and "### Human" in chat and "### Assistant" in chat
    assert "no session log in this run directory" in chat  # fixtures carry no session log
    assert "<details>" in code and "<b>bash</b>" in code
    assert "## Workspace changes" in code  # fixture has workspace.diffstat.txt
    # explicit run dirs: no index written
    assert not (out / "index.md").exists()


def test_discovery_writes_index(rt, tmp_path, synthetic_run):
    out = tmp_path / "out"
    rc = rt.main(["--runs-root", str(tmp_path), "--out", str(out)])
    assert rc == 0
    index = (out / "index.md").read_text()
    assert "[code-m-s-r1.md](code-m-s-r1.md)" in index
    assert "| 1/2 |" in index  # one of two thinking blocks had text
    assert "Retired attempts" not in index


def test_every_transcript_row_is_visible(rt, synthetic_run):
    text = rt.Renderer(synthetic_run).render()
    assert "> please look at ```weird``` thing" in text
    assert "Done \\| with a pipe." not in text  # prose is not table-escaped
    assert "Done | with a pipe." in text
    assert "<b>Bash</b> <code>cat f.md</code>" in text
    assert "<b>Read</b> <code>/tmp/x.py</code>" in text
    assert "File does not exist" in text
    assert "> note — turn 1 ended on a tool call" in text
    assert "*simulator: 7 output tokens*" in text


def test_fences_outgrow_backticks_in_content(rt, synthetic_run):
    text = rt.Renderer(synthetic_run).render()
    # the result held a 4-backtick fence, so its wrapper must use at least 5
    assert "`````\n```python\nx = 1\n```\n````\nfour\n````\n`````" in text


def test_headings_in_messages_are_demoted(rt, synthetic_run):
    text = rt.Renderer(synthetic_run).render()
    assert "\n##### Plan\n" in text          # assistant's "## Plan" pushed below "### Assistant"
    assert "\n## Plan\n" not in text
    assert "> #### not a heading" in text     # human text likewise
    assert rt.demote_headings("```\n# in code\n```") == "```\n# in code\n```"


def test_turn_usage_lands_where_the_harness_put_it(rt, synthetic_run):
    text = rt.Renderer(synthetic_run).render()
    # turn 1 ended on a tool call: usage sits on the tool_result row
    assert "*turn usage: 100 output tokens (20 thinking) · context 1,000 tokens · 5 s*" in text
    # turn 2 ended in prose: usage sits on the turn-final reply
    assert "*turn-final reply · 200 output tokens (20 thinking) · 2.1 min*" in text


def test_thinking_from_session_log(rt, synthetic_run):
    text = rt.Renderer(synthetic_run).render()
    assert "<summary><i>assistant thinking</i> — 6 words</summary>" in text
    assert "I should read the file first." in text
    # the thinking precedes the text record it was attached to
    assert text.index("I should read the file first.") < text.index("##### Plan")
    assert "1 of 2 thinking blocks have recoverable text" in text
    quiet = rt.Renderer(synthetic_run, thinking=False).render()
    assert "assistant thinking" not in quiet and "I should read the file first." not in quiet
    assert "(20 thinking)" in quiet  # the token counts stay; only the text is left out


def test_full_tools_and_error_flag(rt, synthetic_run):
    default = rt.Renderer(synthetic_run).render()
    full = rt.Renderer(synthetic_run, full_tools=True).render()
    assert "FULL FULL" not in default and "FULL FULL" in full
    assert "· result 19 chars · <b>error</b>" in default  # is_error comes from the session log
    assert "**Result** (error)" in default


def test_retired_attempt_named_and_sectioned(rt, tmp_path):
    rows = [_row(0, 1, "human_sim", "message", "hi"),
            _row(1, 1, "assistant", "message", "hello", is_turn_final=True)]
    meta = dict(META, status="error", stop_cause="error", error="boom", finished_at=None)
    _write_run(tmp_path, "r1.failed-20260824T181729Z", rows, meta)
    _write_run(tmp_path, "r1", rows, META)
    out = tmp_path / "out"
    assert rt.main(["--runs-root", str(tmp_path), "--out", str(out)]) == 0
    assert (out / "code-m-s-r1.failed-20260824T181729Z.md").exists()
    retired = (out / "code-m-s-r1.failed-20260824T181729Z.md").read_text()
    assert "**retired attempt** `.failed-20260824T181729Z`" in retired
    assert "| error | boom |" in retired
    assert "(not finished)" in retired
    index = (out / "index.md").read_text()
    assert "## Retired attempts" in index
    assert index.index("code-m-s-r1.md") < index.index("Retired attempts") < index.index("r1.failed-")


def test_orphan_result_and_truncated_json_do_not_crash(rt, tmp_path):
    rows = [_row(0, 1, "human_sim", "message", "hi"),
            _row(1, 1, "assistant", "tool_result", "stray"),
            _row(2, 1, "assistant", "tool_use", 'Bash {"command": "echo ' + "x" * 50 + '… [truncated, 3000 chars total]'),
            _row(3, 1, "assistant", "tool_result", "ok")]
    rdir = _write_run(tmp_path, "r1", rows, META)
    text = rt.Renderer(rdir).render()
    assert "(result with no matching call)" in text
    assert "stray" in text and "ok" in text
    assert '<code>{"command": "echo xxxx' in text  # unparseable (truncated) input: the raw text is the gist
    assert "truncated, 3000 chars total" in text


def test_parallel_results_pair_by_id_not_position(rt, tmp_path):
    """Two calls issued together; the second one's result is logged first."""
    rows = [_row(0, 1, "human_sim", "message", "go"),
            _row(1, 1, "assistant", "tool_use", 'Bash {"command": "slow"}', raw_ref="cli_session.jsonl#u-a"),
            _row(2, 1, "assistant", "tool_use", 'Read {"file_path": "fast.txt"}', raw_ref="cli_session.jsonl#u-b"),
            _row(3, 1, "assistant", "tool_result", "FAST RESULT", raw_ref="cli_session.jsonl#u-rb"),
            _row(4, 1, "assistant", "tool_result", "SLOW RESULT", raw_ref="cli_session.jsonl#u-ra")]
    session = [
        {"type": "assistant", "uuid": "u-a", "message": {"content": [{"type": "tool_use", "id": "t-a", "name": "Bash", "input": {"command": "slow"}}]}},
        {"type": "assistant", "uuid": "u-b", "message": {"content": [{"type": "tool_use", "id": "t-b", "name": "Read", "input": {"file_path": "fast.txt"}}]}},
        {"type": "user", "uuid": "u-rb", "message": {"content": [{"type": "tool_result", "tool_use_id": "t-b", "content": "FAST RESULT"}]}},
        {"type": "user", "uuid": "u-ra", "message": {"content": [{"type": "tool_result", "tool_use_id": "t-a", "content": "SLOW RESULT"}]}},
    ]
    with_log = _write_run(tmp_path / "a", "r1", rows, META, session)
    text = rt.Renderer(with_log).render()
    bash_block = text.split("<b>Bash</b>")[1].split("</details>")[0]
    read_block = text.split("<b>Read</b>")[1].split("</details>")[0]
    assert "SLOW RESULT" in bash_block and "FAST RESULT" not in bash_block
    assert "FAST RESULT" in read_block and "SLOW RESULT" not in read_block
    # without a session log there is nothing to pair on; positional is the fallback
    without_log = _write_run(tmp_path / "b", "r1", rows, META)
    text = rt.Renderer(without_log).render()
    assert "FAST RESULT" in text.split("<b>Bash</b>")[1].split("</details>")[0]


def test_stdout_mode(rt, capsys):
    assert rt.main([str(FIXTURES / "example_chat_run"), "--stdout"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# chat-stub-t01-r1\n")
