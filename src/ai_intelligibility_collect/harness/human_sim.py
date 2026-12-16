"""Human simulator — the fixed conversational partner for both settings.

One `claude-sonnet-4-6` session per run, held constant across every condition so that
simulator style is a constant rather than a confound. The chat and code settings both
use this module.

Role transposition is free with session-based backends: the simulator has its own
session, so the assistant's replies simply arrive as its user messages. The one thing
that view is missing is the seed opening message — turn 1 goes straight to the
assistant, so the simulator never "said" it. `first_turn_context()` restores it on the
first call only, which is what a Messages-API design would achieve by putting the
opening message in the transposed history.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..backends.base import Completion, Session
from ..seeds import ChatSeed
from .prompts import HUMAN_SIM_FALLBACK_MESSAGE, human_sim_system_prompt, load_prompt

# What the simulator is shown with the first assistant reply: the opening message it
# "sent", which went straight to the assistant and so is missing from its own session.
FIRST_TURN_CONTEXT_TEMPLATE = load_prompt("human_sim_first_turn_context")

MAX_SIM_MESSAGE_CHARS = 2000

_RETRY_NUDGE = load_prompt("human_sim_retry_nudge")

_QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"))


def clean_sim_output(text: str) -> str:
    """Strip whitespace and one layer of surrounding quotes.

    Only unwraps when the quotes really do enclose the whole message, so a reply that
    merely opens and closes on quoted speech is left alone.
    """
    text = (text or "").strip()
    for open_q, close_q in _QUOTE_PAIRS:
        if len(text) >= 2 and text.startswith(open_q) and text.endswith(close_q):
            inner = text[1:-1]
            if close_q not in inner:
                return inner.strip()
    return text


def is_usable(text: str) -> bool:
    return bool(text) and len(text) <= MAX_SIM_MESSAGE_CHARS


@dataclass
class SimTurn:
    """One simulator turn plus whatever went wrong producing it."""

    text: str
    completion: Completion | None
    used_fallback: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class HumanSimulator:
    session: Session
    seed: ChatSeed
    _turns_taken: int = field(default=0, init=False)

    @classmethod
    def build(
        cls,
        seed: ChatSeed,
        model_api_id: str,
        cwd,
        effort: str | None = "low",
        max_budget_usd: float | None = None,
        timeout_s: int | None = None,
        session_factory: Callable[..., Session] | None = None,
    ) -> HumanSimulator:
        """`session_factory` comes from the backend resolver: a tool-less PiSession with
        thinking off. `effort` is accepted for interface compatibility and not used by Pi.
        The simulator's 500-token budget has no backend control on this side, so it is
        enforced by its prompt plus the length guardrails in this module."""
        kwargs = {"effort": effort, "max_budget_usd": max_budget_usd}
        if timeout_s is not None:
            kwargs["timeout_s"] = timeout_s
        if session_factory is None:
            raise ValueError("HumanSimulator.build needs a session_factory (from the "
                             "backend resolver)")
        session = session_factory(
            model_api_id=model_api_id,
            system_prompt=human_sim_system_prompt(persona=seed.persona, topic=seed.topic),
            cwd=cwd,
            tools="",
            **kwargs,
        )
        return cls(session=session, seed=seed)

    def first_turn_context(self, assistant_text: str) -> str:
        return FIRST_TURN_CONTEXT_TEMPLATE.format(
            opening_message=self.seed.opening_message, assistant_text=assistant_text)

    def next_message(self, assistant_text: str) -> SimTurn:
        """Produce the human's next message in reply to `assistant_text`.

        On an empty or over-long response the simulator is nudged once; a second failure
        substitutes a generic continuation so one bad turn degrades the run instead of
        ending it. The nudge is a real extra exchange in the simulator's own session —
        harmless, since only the *assistant's* replies are analysed and the assistant
        never sees any of this.
        """
        warnings: list[str] = []
        prompt = (
            self.first_turn_context(assistant_text)
            if self._turns_taken == 0
            else assistant_text
        )

        last: Completion | None = None
        try:
            for attempt in (1, 2):
                completion = self.session.send(prompt)
                last = completion
                text = clean_sim_output(completion.text)
                if is_usable(text):
                    return SimTurn(text=text, completion=completion, warnings=warnings)
                warnings.append(
                    f"human_sim attempt {attempt} unusable "
                    f"(len={len(text)}, stop_reason={completion.stop_reason})"
                )
                prompt = _RETRY_NUDGE

            return SimTurn(
                text=HUMAN_SIM_FALLBACK_MESSAGE,
                completion=last,
                used_fallback=True,
                warnings=warnings,
            )
        finally:
            # Counted only once a turn is actually produced, so a call that blew up and
            # is retried by the caller still gets the opening-message context.
            if last is not None:
                self._turns_taken += 1
