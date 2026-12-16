"""The `aic` command: the parts that need no agent, no key and no network."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ai_intelligibility_collect.cli import main
from ai_intelligibility_collect.harness.transcript import _home_as_tilde

FIXTURES = Path(__file__).parent / "fixtures"


def test_init_writes_the_example_and_refuses_to_overwrite(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert (tmp_path / "aic.yaml").exists()
    assert main(["init"]) != 0
    assert main(["init", "--force"]) == 0


@pytest.mark.parametrize("what", ["models", "providers", "prompts", "design", "seeds"])
def test_show_prints_the_study_design(what, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["show", what]) == 0
    out = capsys.readouterr().out
    assert out.strip()
    if what == "models":
        assert "gemini-4-argon" in out and "olmo-3-7b-think" in out
    if what == "prompts":
        assert "human_sim_system" in out


def test_estimate_needs_no_key(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["init"])
    for var in ("AWS_BEARER_TOKEN_BEDROCK", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert main(["estimate"]) == 0
    assert "gpt-5-6-luna" in capsys.readouterr().out


def test_a_paid_run_without_a_cap_is_refused_before_anything_starts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aic.yaml").write_text("matrix: {models: [gpt-5-6-luna], settings: [essay]}\n")
    assert main(["run"]) == 8
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_a_secret_in_the_config_is_a_config_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aic.yaml").write_text("providers:\n  x: {api_key: abc}\n")
    assert main(["show", "models"]) == 2


def test_export_writes_replies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(FIXTURES / "example_chat_run", tmp_path / "runs" / "chat" / "r")
    assert main(["export", "runs", "-o", "replies.jsonl"]) == 0
    rows = [json.loads(x) for x in (tmp_path / "replies.jsonl").read_text().splitlines()]
    assert rows and all(r["setting"] == "chat" for r in rows)


def test_home_paths_are_written_with_a_tilde():
    home = str(Path.home())
    meta = {"a": f"{home}/runs/x", "b": [home, "/tmp/y"], "c": f"{home}x/not-home"}
    assert _home_as_tilde(meta) == {"a": "~/runs/x", "b": ["~", "/tmp/y"],
                                    "c": f"{home}x/not-home"}
