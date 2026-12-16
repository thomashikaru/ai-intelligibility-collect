"""The seeds are part of the condition. The essay assignments are byte-for-byte the
PERSUADE 2.0 text, and these hashes pin them: changing a hash here is a decision to
collect under a different prompt. The chat and code seeds are pinned by count and id."""
from __future__ import annotations

import json
import shutil

import pytest

from ai_intelligibility_collect import seeds as S
from ai_intelligibility_collect.seeds import (
    ESSAY_SEEDS_DIR,
    get_essay_seed,
    load_chat_seeds,
    load_code_seeds,
    load_essay_seeds,
)

FROZEN_ASSIGNMENT_SHA256 = {
    "e01": "b3491980ffc6386bfdbd252c3fc843aa1c04b09ef9ad6589e6f055e712665a03",
    "e02": "722c0c4528888fcb78ef34134d37ff10a41f7177c7659718e0b45ef55e5c5406",
    "e03": "b52c8e4be87737f0c4bfb93504193ab2163b29f4b124c55d96ae8a9a8b572dc3",
    "e04": "530c9071a7aa5155adbab26b1654a308d515f0d9d8484cf15d333546e46a6306",
    "e05": "7544b654b485f5b7bb176a2d14827b85320ea1d0ddd301ec72e65412e979fdcd",
    "e06": "a0321792990dee98f9892078d728cdccf65e22eba717f1093dfb83691cad2be1",
    "e07": "4390841ef8a800f55c145e221bdc26aa7a6ead9dd9884994314b8b3bf48af1ac",
}


def test_the_seven_prompts_are_pinned():
    seeds = load_essay_seeds()
    assert {k: s.assignment_sha256 for k, s in seeds.items()} == FROZEN_ASSIGNMENT_SHA256


def test_e05_keeps_the_csvs_trailing_space():
    assert get_essay_seed("e05").assignment.endswith("position. ")


def test_letter_prompts_address_the_principal():
    for pid in ("e01", "e02", "e04"):
        assert "principal" in get_essay_seed(pid).assignment.lower()


def test_an_edited_seed_file_is_refused(tmp_path):
    shutil.copytree(ESSAY_SEEDS_DIR, tmp_path / "essay")
    path = tmp_path / "essay" / "e03.json"
    rec = json.loads(path.read_text())
    rec["assignment"] = rec["assignment"].rstrip(".") + "!"
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="does not match its sha256"):
        load_essay_seeds(tmp_path / "essay")


def test_an_unknown_seed_is_a_key_error():
    with pytest.raises(KeyError, match="e08"):
        get_essay_seed("e08")


def test_the_paper_seeds_are_all_there():
    assert sorted(load_chat_seeds()) == [f"t{i:02d}" for i in range(1, 11)]
    assert sorted(load_code_seeds()) == [f"c{i:02d}" for i in range(1, 11)]
    for seed in load_code_seeds().values():
        assert len(seed.sha) == 40 and len(seed.tarball_sha256) == 64
        assert seed.url.startswith("https://github.com/")


def test_extra_seed_files_are_merged_over_the_packaged_ones(tmp_path):
    mine = tmp_path / "topics.json"
    base = load_chat_seeds()["t01"].model_dump()
    mine.write_text(json.dumps([{**base, "seed_id": "my01"}, {**base, "topic": "changed"}]))
    S.use_extra_seeds({"chat": mine})
    try:
        seeds = load_chat_seeds()
        assert "my01" in seeds and seeds["t01"].topic == "changed" and "t02" in seeds
    finally:
        S.use_extra_seeds({})


def test_the_persuade_licence_ships_with_the_seeds():
    text = (ESSAY_SEEDS_DIR.parent / "LICENSE-PERSUADE.md").read_text()
    assert "CC BY-NC-SA 4.0" in text and "Crossley" in text
