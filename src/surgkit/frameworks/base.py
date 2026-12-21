"""The interfaces of the four kinds of framework SurgKit integrates.

A framework plays one *role*, and each role has one small interface:

=============  ==========================  ======================================
role           class                       what it does
=============  ==========================  ======================================
policy         :class:`Policy`             observation -> action (or action chunk)
world_model    :class:`WorldModel`         frames + actions -> future frames
perception     :class:`Perception`         image or volume -> named arrays
reasoner       :class:`Reasoner`           image or volume + question -> text
agent          :class:`Agent`              task in words -> answer and log
=============  ==========================  ======================================

Like simulator backends, adapter modules must be importable without the
framework installed.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

import numpy as np

from ..types import EnvSpec, Observation

if TYPE_CHECKING:  # pragma: no cover
    from ..simulators.base import SurgEnv

ROLES = ("policy", "world_model", "perception", "reasoner", "agent")

#: What perception models and reasoners accept as their image: an array, or
#: the path of an image or volume file.  A file carries what an array cannot
#: (voxel spacing, orientation), so medical volumes are best given as paths.
ImageInput = Union[np.ndarray, str]


class Framework(abc.ABC):
    """Common base of all framework adapters."""

    role: str = ""
    #: Registry name; filled in by :func:`surgkit.load`.
    name: str = ""

    def close(self) -> None:
        """Release models and connections.  Safe to call more than once."""

    def __enter__(self) -> "Framework":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class Policy(Framework):
    """Maps observations to actions."""

    role = "policy"
    spec: Optional[EnvSpec] = None

    def bind(self, env: "SurgEnv") -> None:
        """Tell the policy which environment it is about to control.

        Called once by the rollout loop before the first episode.  Policies use
        it to read the action layout and camera names.
        """
        self.bind_spec(env.spec)

    def bind_spec(self, spec: EnvSpec) -> None:
        """As :meth:`bind`, for callers that hold only the spec."""
        self.spec = spec

    def reset(self) -> None:
        """Forget everything about the previous episode."""

    @abc.abstractmethod
    def act(self, obs: Observation) -> np.ndarray:
        """Return an action ``(dim,)`` or a chunk of future actions ``(T, dim)``."""


class WorldModel(Framework):
    """Predicts future camera frames from past frames and an action sequence."""

    role = "world_model"

    @abc.abstractmethod
    def generate(
        self,
        frames: np.ndarray,
        actions: np.ndarray,
        *,
        prompt: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Roll the model forward.

        ``frames`` is ``uint8 (T0, H, W, 3)`` context (at least one frame),
        ``actions`` is ``float32 (T, D)``.  Returns the generated frames as
        ``uint8 (T', H', W', 3)``; how ``T'`` relates to ``T`` is a property of
        the model and is given by :attr:`frames_per_action`.
        """

    #: Generated frames per conditioning action, if the model fixes it.
    frames_per_action: Optional[float] = None
    #: Number of actions one call must be given, if the model fixes it.
    actions_per_call: Optional[int] = None


class Perception(Framework):
    """Turns an image or a volume into named arrays (masks, scores, ...)."""

    role = "perception"

    @abc.abstractmethod
    def predict(self, image: ImageInput, **kwargs: Any) -> Dict[str, np.ndarray]:
        """Run the model on one image ``(H, W, 3)`` or volume ``(D, H, W)``.

        Adapters for volumetric models also accept the path of a volume file
        (NIfTI); see :data:`ImageInput`.
        """


@dataclass
class Answer:
    """What a reasoner said about one image.

    ``text`` is the answer proper.  ``reasoning`` holds the model's visible
    chain of thought where it produces one, and ``raw`` the undivided output.
    """

    text: str
    reasoning: str = ""
    raw: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "reasoning": self.reasoning,
            "raw": self.raw,
            "extras": dict(self.extras),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Answer":
        return cls(
            text=str(data.get("text", "")),
            reasoning=str(data.get("reasoning", "")),
            raw=str(data.get("raw", "")),
            extras=dict(data.get("extras", {})),
        )


class Reasoner(Framework):
    """Answers a question in words about an image or a volume."""

    role = "reasoner"

    @abc.abstractmethod
    def ask(self, image: ImageInput, question: str, **kwargs: Any) -> Answer:
        """Answer ``question`` about ``image`` (an array or a file path)."""


@dataclass
class AgentResult:
    """What an agent produced for one task."""

    answer: str
    log: List[str] = field(default_factory=list)
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"answer": self.answer, "log": list(self.log), "extras": dict(self.extras)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentResult":
        return cls(
            answer=str(data.get("answer", "")),
            log=[str(x) for x in data.get("log", [])],
            extras=dict(data.get("extras", {})),
        )


class Agent(Framework):
    """Solves a task given in words, possibly by calling tools."""

    role = "agent"

    @abc.abstractmethod
    def run(self, task: str, **kwargs: Any) -> AgentResult:
        """Work on ``task`` and return the final answer with the step log."""

    def add_tool(self, fn: Callable[..., Any]) -> None:
        """Make a Python function callable by the agent."""
        raise NotImplementedError("{} does not accept custom tools".format(type(self).__name__))
