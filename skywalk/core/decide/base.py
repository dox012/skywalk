"""Decider contract: bounded, typed judgments answered by a fast backend.

Backends: structured output on any configured provider
(`structured:<provider spec>`) and the offline `local` heuristic decider.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence, runtime_checkable

from ..types import Frame

__all__ = [
    "Question",
    "Answer",
    "Decider",
    "Frame",
    "addressed_to_agent",
    "backchannel",
    "step_done",
    "risk",
    "needs_replan",
    "MalformedDecision",
]


class MalformedDecision(ValueError):
    """The backend answered, but with nothing usable: an error status, no
    JSON, an empty or incomplete answer set, a wrong type or an out-of-range
    value. Unlike a backend that cannot be reached, this fails closed: the
    safety gate asks instead of falling back to the offline check. The
    message never carries the reply body or the URL."""


@dataclass
class Question:
    name: str
    kind: Literal["predicate", "choice", "score"]
    instructions: str
    options: list[str] | None = None  # for choice
    levels: int | None = None  # for score (2-10)


@dataclass
class Answer:
    name: str
    kind: str
    probability: float | None = None  # predicate
    choice: str | None = None  # choice
    probabilities: dict[str, float] | None = None
    score: float | None = None  # score (0 .. levels-1; may be fractional)
    latency_ms: float = 0.0
    backend: str = ""
    confidence: float | None = None  # choice confidence when the backend reports it (Decisions API)


@runtime_checkable
class Decider(Protocol):
    name: str

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict | None = None,
    ) -> list[Answer]: ...


# The five standard questions. Builders keep wording in one place
# so every backend sees identical instructions.


def addressed_to_agent() -> Question:
    return Question(
        name="addressed_to_agent",
        kind="predicate",
        instructions=(
            "Is this transcript chunk a request or instruction addressed to the computer "
            "assistant (as opposed to background talk, a phone call, or the user talking "
            "to someone else)?"
        ),
    )


def backchannel() -> Question:
    return Question(
        name="backchannel",
        kind="predicate",
        instructions=(
            "Is this short utterance a backchannel acknowledgement or listening cue (for "
            "example 嗯、嗯嗯、对、是的、好的、好吧、行、可以、没错、哦、okay, mm-hmm, yes, "
            "right, got it; or, when state.assistant_speaking is true, 继续、然后呢、接着) "
            "that merely signals the user is listening or agrees, rather than a new request, "
            "instruction, correction, or a command to stop or change what the assistant is doing? "
            "Any utterance asking the assistant to do something or giving new information is not "
            "a backchannel."
        ),
    )


def step_done() -> Question:
    return Question(
        name="step_done",
        kind="predicate",
        instructions=(
            "Looking at the latest screenshot and the commands reported in the text, has the expected effect "
            "described in the text happened? Some effects remove something from the screen: a task to close, "
            "quit or dismiss an app, window, dialog or tab is done when it is no longer shown and the commands "
            "show the close ran; do not require the closed window to still be visible. An earlier action hidden "
            "by a later one (a key pressed, then the window closed) also counts as done when the commands show "
            "it ran. Moving the mouse pointer is not drawn in screenshots: a task only to move the pointer is "
            "done when the commands show the move ran. Judge everything else from the screenshot; do not count "
            "an effect the screenshot contradicts."
        ),
    )


def risk(levels: int = 5) -> Question:
    return Question(
        name="risk",
        kind="score",
        instructions=(
            "Is executing this computer action right now irreversible and high-risk? High "
            "only for: sending a message, email or post (pressing Send, or Return in a "
            "message box), deleting files or data, purchases and payments, entering a "
            "password or other credentials. Everything else is low, even when it changes "
            "something: opening, navigating, scrolling, typing into ordinary fields, "
            "editing a draft, saving, closing or quitting an app, dragging, copying, pasting."
        ),
        levels=levels,
    )


def needs_replan() -> Question:
    return Question(
        name="needs_replan",
        kind="predicate",
        instructions=(
            "Given the latest screenshot and the plan in the text, is the plan stale "
            "(the screen changed in a way that makes the remaining steps wrong, e.g. a "
            "dialog, error, login wall or a different app appeared)?"
        ),
    )
