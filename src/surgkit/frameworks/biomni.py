"""Adapter for Biomni, Stanford's general-purpose biomedical AI agent.

https://biomni.stanford.edu -- written against upstream commit ``7748868``
(2026-11-16, version 0.0.8).

In SurgKit, Biomni plays the *agent* role: it takes a task in words, plans,
writes and runs code, and returns an answer with the log of its steps.  With
:func:`surgkit_tools` it can also call SurgKit itself (list tasks, run and
evaluate policies in a simulator).

.. warning::

   **Biomni executes the code its language model writes, in the process it
   runs in and with that process's privileges**; there is no sandbox (its
   README says so).  Do not load it into a process you care about.  Run it as
   a SurgKit worker inside a container or a throw-away environment
   (``[frameworks.biomni] python = "..."`` in the config, or ``surgkit serve``
   in a container) and treat everything it can reach as exposed.

Other things to know: the agent needs an API key for its language model
(``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``, ...); by default the adapter skips
Biomni's ~11 GB data-lake download, which disables the tools that need it
(``download_data_lake=True`` restores upstream's behaviour); Biomni's bundled
datasets carry mixed licences, some non-commercial.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

from ..errors import SurgKitError
from .base import Agent, AgentResult

_SOLUTION = re.compile(r"<solution>(.*?)</solution>", re.DOTALL)


def extract_answer(final: Any) -> str:
    """The text inside the last ``<solution>`` tag of Biomni's final message, else all of it."""
    text = final if isinstance(final, str) else str(final)
    matches = _SOLUTION.findall(text)
    return (matches[-1] if matches else text).strip()


class BiomniAgent(Agent):
    """Biomni's ``A1`` agent as a SurgKit agent.

    Parameters
    ----------
    path:
        Directory for Biomni's data (created if missing).
    llm, source:
        Model name and provider (``"Anthropic"``, ``"OpenAI"``, ...); ``None``
        uses Biomni's configuration and environment variables.
    download_data_lake:
        Download Biomni's data lake (~11 GB) at construction.
    timeout_seconds:
        Limit for each code execution of the agent.
    tools:
        Functions to register with :meth:`add_tool` right away, or the string
        ``"surgkit"`` for :func:`surgkit_tools`.
    """

    def __init__(
        self,
        path: str = "./data",
        *,
        llm: Optional[str] = None,
        source: Optional[str] = None,
        download_data_lake: bool = False,
        timeout_seconds: int = 600,
        use_tool_retriever: Optional[bool] = None,
        commercial_mode: Optional[bool] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        tools: Any = None,
    ) -> None:
        try:
            from biomni.agent import A1
        except ImportError as exc:
            raise SurgKitError("cannot import Biomni ({}); pip install biomni".format(exc)) from None
        arguments: Dict[str, Any] = {"path": path, "timeout_seconds": timeout_seconds}
        for name, value in (
            ("llm", llm),
            ("source", source),
            ("use_tool_retriever", use_tool_retriever),
            ("commercial_mode", commercial_mode),
            ("base_url", base_url),
            ("api_key", api_key),
        ):
            if value is not None:
                arguments[name] = value
        if not download_data_lake:
            arguments["expected_data_lake_files"] = []  # upstream's switch for "download nothing"
        self._agent = A1(**arguments)
        if tools == "surgkit":
            tools = surgkit_tools()
        for fn in tools or []:
            self.add_tool(fn)

    def run(self, task: str, **kwargs: Any) -> AgentResult:
        log, final = self._agent.go(task)
        return AgentResult(
            answer=extract_answer(final),
            log=[str(step) for step in (log or [])],
            extras={"final_message": final if isinstance(final, str) else str(final)},
        )

    def add_tool(self, fn: Callable[..., Any]) -> None:
        """Register a Python function as a tool.

        Biomni derives the tool's description from the function's source code
        with a language-model call, so the function must be defined in a file
        and have a docstring and type hints.
        """
        self._agent.add_tool(fn)

    def close(self) -> None:
        self._agent = None


# -- SurgKit as tools for an agent ---------------------------------------------


def surgkit_list_tasks(simulator: str = "") -> List[Dict[str, Any]]:
    """List the surgical-robot simulation tasks SurgKit knows.

    Args:
        simulator: Restrict the list to one simulator ("surrol", "orbit-surgical",
            "sonogym", "i4h", "toy"); empty for all.

    Returns:
        One dict per task with its id ("simulator/task"), robot and description.
    """
    import surgkit

    return [
        {"id": t.id, "robot": t.robot, "description": t.description, "has_expert": t.oracle}
        for t in surgkit.list_tasks(simulator or None)
    ]


def surgkit_evaluate(env_id: str, policy: str = "oracle", episodes: int = 5, base_seed: int = 0) -> Dict[str, Any]:
    """Run a policy in a surgical-robot simulation task and report its success rate.

    Args:
        env_id: Task id of the form "simulator/task", from surgkit_list_tasks.
        policy: Name of the policy: "oracle" (the simulator's scripted expert),
            "random", "zero", or a configured learned policy such as "groot-h".
        episodes: Number of episodes to run; each uses seed base_seed + i.
        base_seed: Seed of the first episode.

    Returns:
        A summary dict: episodes run, success_rate with its 95% interval,
        mean return, mean episode length and task metrics.
    """
    import surgkit
    from surgkit.eval import evaluate

    env = surgkit.make(env_id)
    try:
        model = surgkit.load(policy)
        try:
            report = evaluate(env, model, episodes=int(episodes), base_seed=int(base_seed), policy_name=policy)
        finally:
            model.close()
    finally:
        env.close()
    return report.summary()


def surgkit_tools() -> List[Callable[..., Any]]:
    """The SurgKit functions an agent may call."""
    return [surgkit_list_tasks, surgkit_evaluate]
