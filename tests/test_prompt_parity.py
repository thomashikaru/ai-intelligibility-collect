"""Every fixed prompt renders byte-identically to what the paper's collection sent.

`tests/data/golden_prompts.json` holds SHA-256 hashes computed from the code that
collected the paper's data, before the prompts were moved into text files. A failure
here means a run would no longer be comparable with the paper's: if the change is
deliberate, it belongs in the `custom` track, not in these files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ai_intelligibility_collect.backends import text_completion as T
from ai_intelligibility_collect.config import load_provider_registry
from ai_intelligibility_collect.harness import human_sim as H
from ai_intelligibility_collect.harness import prompts as P
from ai_intelligibility_collect.paths import PROMPTS_DIR
from ai_intelligibility_collect.seeds import load_chat_seeds, load_code_seeds

GOLDEN = json.loads((Path(__file__).parent / "data" / "golden_prompts.json").read_text())


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


FILES = sorted(k for k in GOLDEN if not k.startswith("_"))


@pytest.mark.parametrize("name", FILES)
def test_each_prompt_file_is_the_papers_text(name):
    # The file ends with one newline that is not part of the prompt.
    assert h(P.load_prompt(name.removesuffix(".txt"))) == GOLDEN[name], name


def test_every_prompt_file_is_pinned():
    on_disk = {p.name for p in PROMPTS_DIR.glob("*.txt")}
    assert on_disk == set(FILES)


def test_the_retry_nudge_is_the_file():
    assert h(H._RETRY_NUDGE) == GOLDEN["human_sim_retry_nudge.txt"]


def test_the_rendered_prompts_and_frames():
    r = GOLDEN["_rendered"]
    assert P.CHAT_ASSISTANT_SYSTEM_PROMPT_SHA256 == r["chat_system_prompt_claude"]
    assert h(P.essay_assistant_system_prompt()) == r["essay_system_prompt_claude"]
    assert P.HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE_SHA256 == r["human_sim_template"]
    assert P.ESSAY_ASSISTANT_SYSTEM_PROMPT_TEMPLATE_SHA256 == r["essay_template"]
    assert P.CODE_SESSION_HANDOFF_REQUEST_SHA256 == r["handoff"]
    assert P.CODE_SESSION_RECAP_REQUEST_SHA256 == r["recap"]
    assert T.FRAME_SHA256 == r["text_frame"]
    assert T.DOCUMENT_FRAME_SHA256 == r["document_frame"]


@pytest.mark.parametrize("provider", sorted(
    k for k in GOLDEN["_identity"] if k in load_provider_registry()))
def test_each_vendors_identity_prompt(provider):
    p = load_provider_registry()[provider]
    want = GOLDEN["_identity"][provider]
    assert h(P.chat_assistant_system_prompt(p.assistant_name, p.vendor_name)) == want["chat"]
    assert h(P.essay_assistant_system_prompt(p.assistant_name, p.vendor_name)) == want["essay"]


def test_every_paper_provider_has_a_golden_identity():
    paper = {k for k in load_provider_registry().providers
             if k.startswith(("bedrock", "vertex", "selfhost"))}
    assert paper <= set(GOLDEN["_identity"])


def test_the_simulator_prompt_for_every_chat_seed():
    seeds = load_chat_seeds()
    assert set(seeds) == set(GOLDEN["_human_sim_chat"])
    for k, s in seeds.items():
        assert h(P.human_sim_system_prompt(s.persona, s.topic)) == GOLDEN["_human_sim_chat"][k], k


def test_the_simulator_prompt_and_opening_message_for_every_code_seed():
    seeds = load_code_seeds()
    assert set(seeds) == set(GOLDEN["_human_sim_code"]) == set(GOLDEN["_code_opening"])
    for k, s in seeds.items():
        sim = P.human_sim_system_prompt(P.CODE_HUMAN_SIM_PERSONA,
                                        P.code_human_sim_topic(s.name, s.language, s.domain))
        assert h(sim) == GOLDEN["_human_sim_code"][k], k
        assert h(P.code_opening_message(s.name, s.language, s.test_cmd)) \
            == GOLDEN["_code_opening"][k], k


def test_the_environment_note():
    assert h(P.code_environment_note("/x/venv/bin/python", True)) == GOLDEN["_code_env_note"]
