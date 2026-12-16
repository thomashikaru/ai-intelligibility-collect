"""The fixed texts of the study, loaded from `data/prompts/*.txt`, and their hashes.

Every text a model is shown that the harness wrote (rather than a seed or another model)
lives in one plain-text file, so it can be read without reading code. Each file holds
the text followed by one newline, which is not part of the text.

These texts are part of the condition. Editing one changes what the models were asked,
and the run's `meta.request_config` records the hashes it used, so a run collected with
an edited prompt is distinguishable from the paper's. `tests/test_prompts.py` pins every
file to the paper's hash; that test failing means the prompt is no longer the paper's.

Where each one is used:

| File | Who sees it |
|---|---|
| chat_assistant_system.txt | the subject, as its system prompt in the chat setting |
| essay_assistant_system.txt | the subject, as its system prompt in the essay setting |
| human_sim_system.txt | the simulated human (chat and code), with the seed's persona and topic |
| human_sim_fallback.txt | the subject, in place of a simulator message that failed twice |
| human_sim_retry_nudge.txt | the simulator, after an unusable message |
| code_opening_message.txt | the subject, as the first human message of a code run |
| code_environment_note.txt | appended to that message when dependencies were pre-installed |
| code_human_sim_persona.txt | the simulator's persona in the code setting |
| code_human_sim_topic.txt | the simulator's topic in the code setting |
| code_human_sim_no_prose.txt | the simulator, when the agent said nothing in a turn |
| code_session_handoff.txt | the subject, as the last human message of every code session |
| code_session_recap.txt | the subject, as the first human message of later code sessions |

The code setting has no assistant system prompt: the agent runs on its own default
prompt and tools, because "the model as an agent, as provided" is what is studied.
"""
from __future__ import annotations

import hashlib
from functools import cache

from ..paths import PROMPTS_DIR


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@cache
def load_prompt(name: str) -> str:
    """The text of `data/prompts/<name>.txt`, without its final newline."""
    text = (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text


# What the assistant is told in chat: one identity sentence plus the setting. Minimal
# and date-free on purpose (a dated prompt adds variance and defeats prefix caching). It
# is not any vendor's production prompt: the condition is "the assistant with a minimal
# prompt", identical for every model except its own name and maker.
CHAT_ASSISTANT_SYSTEM_PROMPT_TEMPLATE = load_prompt("chat_assistant_system")

# The essay setting's system prompt: the chat prompt's identity sentence alone, without
# the "casual conversational setting" framing that would push essays toward chat.
ESSAY_ASSISTANT_SYSTEM_PROMPT_TEMPLATE = load_prompt("essay_assistant_system")

HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE = load_prompt("human_sim_system")

# Substituted after two unusable simulator outputs, so one bad simulator turn degrades a
# run instead of ending it.
HUMAN_SIM_FALLBACK_MESSAGE = load_prompt("human_sim_fallback")

CODE_OPENING_MESSAGE_TEMPLATE = load_prompt("code_opening_message")

# Appended to the opening message in the sandboxed code setting. Two facts the agent
# cannot discover cheaply: the machine is offline, so any `pip install` fails; and the
# dependencies are already installed, in a place the shell's PATH does not point to. One
# sentence, the same for every model and seed: a constant of the condition.
CODE_ENVIRONMENT_NOTE_TEMPLATE = load_prompt("code_environment_note")

# The simulator is the same model in both settings; only its persona changes.
CODE_HUMAN_SIM_PERSONA = load_prompt("code_human_sim_persona")
CODE_HUMAN_SIM_TOPIC_TEMPLATE = load_prompt("code_human_sim_topic")

# The simulator sees prose only (the human messages and the assistant's text), never tool
# calls or their output. Showing it diffs would make it a code reviewer rather than the
# non-expert owner its persona describes.
CODE_HUMAN_SIM_NO_PROSE_MESSAGE = load_prompt("code_human_sim_no_prose")

# The two fixed simulator messages that mark a code session's boundary. The handoff
# request closes every session (the agent writes MEMORY.md); the recap request opens
# every later one, against a simulator that is shown nothing else.
CODE_SESSION_HANDOFF_REQUEST = load_prompt("code_session_handoff")
CODE_SESSION_RECAP_REQUEST = load_prompt("code_session_recap")


def chat_assistant_system_prompt(assistant_name: str = "Claude",
                                 vendor_name: str = "Anthropic") -> str:
    return CHAT_ASSISTANT_SYSTEM_PROMPT_TEMPLATE.format(
        assistant_name=assistant_name, vendor_name=vendor_name
    )


def essay_assistant_system_prompt(assistant_name: str = "Claude",
                                  vendor_name: str = "Anthropic") -> str:
    return ESSAY_ASSISTANT_SYSTEM_PROMPT_TEMPLATE.format(
        assistant_name=assistant_name, vendor_name=vendor_name
    )


CHAT_ASSISTANT_SYSTEM_PROMPT = chat_assistant_system_prompt()


def human_sim_system_prompt(persona: str, topic: str) -> str:
    return HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE.format(persona=persona, topic=topic)


def code_environment_note(python_bin: str | None, installed: bool) -> str:
    """The offline/dependencies sentence, or "" when nothing was installed."""
    if not installed:
        return ""
    where = f" in {python_bin.rsplit('/bin/', 1)[0]}" if python_bin else ""
    return CODE_ENVIRONMENT_NOTE_TEMPLATE.format(where=where)


def code_opening_message(name: str, language: str, test_cmd: str, env_note: str = "") -> str:
    return CODE_OPENING_MESSAGE_TEMPLATE.format(
        name=name, language=language, test_cmd=test_cmd, env_note=env_note
    )


def code_human_sim_topic(name: str, language: str, domain: str) -> str:
    return CODE_HUMAN_SIM_TOPIC_TEMPLATE.format(name=name, language=language, domain=domain)


CHAT_ASSISTANT_SYSTEM_PROMPT_SHA256 = sha256_text(CHAT_ASSISTANT_SYSTEM_PROMPT)
HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE_SHA256 = sha256_text(HUMAN_SIM_SYSTEM_PROMPT_TEMPLATE)
CODE_SESSION_HANDOFF_REQUEST_SHA256 = sha256_text(CODE_SESSION_HANDOFF_REQUEST)
CODE_SESSION_RECAP_REQUEST_SHA256 = sha256_text(CODE_SESSION_RECAP_REQUEST)
ESSAY_ASSISTANT_SYSTEM_PROMPT_TEMPLATE_SHA256 = sha256_text(ESSAY_ASSISTANT_SYSTEM_PROMPT_TEMPLATE)
