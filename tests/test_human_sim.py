"""Unit tests for the human simulator's output guardrails and session view."""
from __future__ import annotations

import pytest

from ai_intelligibility_collect.backends.base import Completion
from ai_intelligibility_collect.harness.human_sim import (
    MAX_SIM_MESSAGE_CHARS,
    HumanSimulator,
    clean_sim_output,
    is_usable,
)
from ai_intelligibility_collect.harness.prompts import (
    HUMAN_SIM_FALLBACK_MESSAGE,
    human_sim_system_prompt,
)
from ai_intelligibility_collect.seeds import ChatSeed


class ScriptedSession:
    """Returns queued texts; records what it was asked."""

    session_id = "sim-session"

    def __init__(self, texts):
        self.texts = list(texts)
        self.prompts = []

    def send(self, user_text: str) -> Completion:
        self.prompts.append(user_text)
        return Completion(
            text=self.texts.pop(0),
            stop_reason="end_turn",
            usage={"input_tokens": 100, "output_tokens": 30,
                   "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                   "thinking_tokens": 0},
            model_reported="claude-sonnet-4-6",
            cost_usd=0.001,
            session_id=self.session_id,
            raw={"uuid": "u1"},
        )


SEED = ChatSeed(
    seed_id="t01",
    topic="picking up a new hobby as an adult",
    opening_message="okay hear me out. i'm 40 and i want to learn guitar",
    persona="curious adult, lowercase",
)


def simulator(texts) -> HumanSimulator:
    return HumanSimulator(session=ScriptedSession(texts), seed=SEED)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('  "just this"  ', "just this"),
        ("'single quoted'", "single quoted"),
        ("“curly quoted”", "curly quoted"),
        ('he said "hi" then left', 'he said "hi" then left'),
        ("plain text", "plain text"),
        ("", ""),
    ],
)
def test_clean_sim_output(raw, expected):
    assert clean_sim_output(raw) == expected


def test_is_usable_bounds():
    assert not is_usable("")
    assert is_usable("x")
    assert is_usable("x" * MAX_SIM_MESSAGE_CHARS)
    assert not is_usable("x" * (MAX_SIM_MESSAGE_CHARS + 1))


def test_first_turn_restores_the_opening_message_then_passes_text_verbatim():
    """Turn 1 goes straight to the assistant, so the simulator never 'said' the opening
    message; without this its first reply would be answering out of nowhere."""
    sim = simulator(["so whats the first chord", "and after that?"])
    sim.next_message("Great idea! Start with an acoustic.")
    sim.next_message("Try G major.")

    first, second = sim.session.prompts
    assert SEED.opening_message in first
    assert "Great idea! Start with an acoustic." in first
    assert second == "Try G major."


def test_normal_turn_returns_cleaned_text():
    sim = simulator(['"nice, whats next"'])
    turn = sim.next_message("Start with an acoustic.")
    assert turn.text == "nice, whats next"
    assert not turn.used_fallback and not turn.warnings


@pytest.mark.parametrize("bad", ["", "   ", "x" * (MAX_SIM_MESSAGE_CHARS + 1)])
def test_unusable_output_is_retried_once(bad):
    sim = simulator([bad, "ok so whats next"])
    turn = sim.next_message("Start with an acoustic.")

    assert turn.text == "ok so whats next"
    assert not turn.used_fallback
    assert len(turn.warnings) == 1
    assert "could not be used" in sim.session.prompts[1]


def test_two_failures_fall_back_to_the_generic_continuation():
    sim = simulator(["", ""])
    turn = sim.next_message("Start with an acoustic.")

    assert turn.text == HUMAN_SIM_FALLBACK_MESSAGE
    assert turn.used_fallback
    assert len(turn.warnings) == 2
    assert turn.completion is not None, "usage from the failed calls must still be billed"


def test_turn_counter_only_advances_on_a_produced_turn():
    """A call that raises is retried by the caller; that retry must still get the
    opening-message context rather than silently losing it."""
    class Exploding(ScriptedSession):
        def send(self, user_text):
            self.prompts.append(user_text)
            raise RuntimeError("subprocess died")

    sim = HumanSimulator(session=Exploding([]), seed=SEED)
    with pytest.raises(RuntimeError):
        sim.next_message("first reply")
    with pytest.raises(RuntimeError):
        sim.next_message("first reply")

    assert all(SEED.opening_message in p for p in sim.session.prompts)


def test_system_prompt_carries_persona_and_topic():
    prompt = human_sim_system_prompt(persona=SEED.persona, topic=SEED.topic)
    assert SEED.persona in prompt and SEED.topic in prompt
    assert "Output ONLY the message text" in prompt


def test_build_uses_low_effort_and_no_tools(tmp_path):
    class RecordingSession:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    sim = HumanSimulator.build(seed=SEED, model_api_id="claude-sonnet-4-6", cwd=tmp_path,
                               session_factory=RecordingSession)
    assert sim.session.effort == "low"
    assert sim.session.tools == ""
    assert SEED.persona in sim.session.system_prompt
