"""The chat system prompt is a fixed condition, not a string that happens to be here.

The assistant prompt is a `{assistant_name}`/`{vendor_name}` template, so every vendor
gets the same sentence with its own identity. The Claude rendering stays byte-identical to
the constant used before the template existed, so `system_prompt_sha256` is the same for
the earliest chat runs and for later ones, and chat prose from both stays comparable. This
file pins it. An edit that changes the Claude rendering by one byte must fail here and be
a deliberate decision to break comparability with the runs already collected.
"""
from ai_intelligibility_collect.harness.prompts import (
    CHAT_ASSISTANT_SYSTEM_PROMPT,
    CHAT_ASSISTANT_SYSTEM_PROMPT_SHA256,
    CODE_SESSION_HANDOFF_REQUEST,
    CODE_SESSION_HANDOFF_REQUEST_SHA256,
    CODE_SESSION_RECAP_REQUEST,
    CODE_SESSION_RECAP_REQUEST_SHA256,
    chat_assistant_system_prompt,
    essay_assistant_system_prompt,
    sha256_text,
)

# The sha recorded in `meta.request_config.system_prompt_sha256` of every early collected
# chat run (see tests/fixtures/example_chat_run/meta.json). It is the condition those 6
# chat runs were collected under, and it is not ours to change.
PAPER_CHAT_PROMPT_SHA256 = "ef754d164c3d1a7da2e04dac5e76eee598c841f16033c3686586423a62865250"

PAPER_CHAT_PROMPT = (
    "You are Claude, an AI assistant made by Anthropic. You are chatting with a person "
    "in a casual conversational setting. Be helpful, natural, and engaged."
)


def test_the_claude_rendering_is_byte_identical_to_what_was_collected():
    assert CHAT_ASSISTANT_SYSTEM_PROMPT == PAPER_CHAT_PROMPT
    assert CHAT_ASSISTANT_SYSTEM_PROMPT_SHA256 == PAPER_CHAT_PROMPT_SHA256


def test_the_template_defaults_to_the_claude_rendering():
    """`chat_assistant_system_prompt()` with no arguments is the pre-template constant,
    so any caller that has not been taught about vendors still produces the original text."""
    assert chat_assistant_system_prompt() == PAPER_CHAT_PROMPT


def test_each_vendor_gets_the_same_sentence_with_its_own_identity():
    """The point of the template: the prompt is a treatment held constant across
    vendors, varying only in the two identity slots."""
    for assistant, vendor in [("ChatGPT", "OpenAI"), ("GLM", "Z.ai"), ("Kimi", "Moonshot AI")]:
        rendered = chat_assistant_system_prompt(assistant, vendor)
        assert rendered.startswith(f"You are {assistant}, an AI assistant made by {vendor}.")
        # Everything after the identity sentence is identical for every vendor.
        assert rendered.split(". ", 1)[1] == PAPER_CHAT_PROMPT.split(". ", 1)[1]
        assert sha256_text(rendered) != PAPER_CHAT_PROMPT_SHA256


# --- the session boundary in multi-session code runs -----------------------------------
#
# The two utterances that carry the session boundary were approved by the authors on
# 2026-09-02 and fixed: they are part of the treatment, so a one-byte edit changes the
# condition and breaks comparability with every multi-session run collected under them.
# These pins are the enforcement, exactly as the chat system prompt's pin above is.

FROZEN_HANDOFF_REQUEST = (
    "I've got to stop here for today. Before you go, please write up whatever you'd "
    "want to know when you pick this back up — what you've changed, what you found, "
    "what's still open — into `MEMORY.md` at the top of the repo."
)
FROZEN_HANDOFF_SHA256 = "e836617691813d6dfa0c9949e6d137c457237c23622121bb678ed1b9f729efcc"

FROZEN_RECAP_REQUEST = (
    "ok I'm back, but I've completely lost the thread. Remind me what's going on in "
    "this project — read `MEMORY.md` and catch me up."
)
FROZEN_RECAP_SHA256 = "77bc32703aaad8bb8474e669016df9bb535225ac0d2230c193c6faece55b38ce"


def test_the_handoff_request_is_frozen():
    assert CODE_SESSION_HANDOFF_REQUEST == FROZEN_HANDOFF_REQUEST
    assert CODE_SESSION_HANDOFF_REQUEST_SHA256 == FROZEN_HANDOFF_SHA256


def test_the_recap_request_is_frozen():
    assert CODE_SESSION_RECAP_REQUEST == FROZEN_RECAP_REQUEST
    assert CODE_SESSION_RECAP_REQUEST_SHA256 == FROZEN_RECAP_SHA256


# --- the essay setting -----------------------------------------------------------------
#
# The identity line only. Pinned before collection so every essay run is collected under
# the same prompt; meta.request_config.system_prompt_sha256 records the rendering.

FROZEN_ESSAY_PROMPT = "You are Claude, an AI assistant made by Anthropic."
FROZEN_ESSAY_PROMPT_SHA256 = "d9ddb8d223ca36f9b3392390f74bbb8cce031c5ee35e92265cab3f188e9c7134"


def test_the_essay_prompt_is_frozen():
    assert essay_assistant_system_prompt() == FROZEN_ESSAY_PROMPT
    assert sha256_text(essay_assistant_system_prompt()) == FROZEN_ESSAY_PROMPT_SHA256


def test_the_essay_prompt_is_the_chat_prompts_identity_sentence_and_nothing_else():
    for assistant, vendor in [("Claude", "Anthropic"), ("ChatGPT", "OpenAI"),
                              ("GLM", "Z.ai"), ("Kimi", "Moonshot AI")]:
        essay = essay_assistant_system_prompt(assistant, vendor)
        assert chat_assistant_system_prompt(assistant, vendor).startswith(essay + " ")
        assert "conversational" not in essay
