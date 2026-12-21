"""Adapter for ORBIT-Surgical, https://orbit-surgical.github.io.

Written against upstream commit ``6e47534`` (2024-12-16), which targets Isaac
Sim 4.1 and Isaac Lab 1.x (the ``omni.isaac.lab`` namespace).  It has not been
ported to Isaac Lab 2, so it needs its own environment; see
``docs/simulation.md``.

Notes on what upstream does and does not provide:

* Tasks come in six variants.  ``-IK-Rel-v0`` (relative end-effector pose) is
  the one closest to how learned policies command surgical robots and is the
  recommended variant; ``-v0`` is joint-position control.
* Upstream registers **no success signal**.  For the Lift tasks the adapter
  adds the ``object_reached_goal`` termination that upstream's own
  demonstration collector uses (object within ``success_threshold`` metres of
  the goal), so an episode ends, successfully, when the object arrives.  For
  the other task families success is unknown and only rewards are reported.
* Observations contain no camera images (upstream spawns a camera only in the
  ECM scene and does not add it to the observations).
* The Handover tasks are unfinished upstream (the observation is only the last
  action); they are listed but not useful yet.
"""

from __future__ import annotations

import importlib
from typing import List, Optional

from ..errors import SurgKitError
from . import isaaclab
from .base import SimulatorBackend, SurgEnv, TaskInfo

_FAMILIES = [
    ("Isaac-Reach-PSM", "dVRK PSM", "move the instrument tip to the target pose"),
    ("Isaac-Reach-ECM", "dVRK ECM", "move the endoscope to the target pose"),
    ("Isaac-Reach-STAR", "STAR", "move the instrument tip to the target pose"),
    ("Isaac-Reach-Dual-PSM", "2x dVRK PSM", "move both instrument tips to their target poses"),
    ("Isaac-Reach-Dual-STAR", "2x STAR", "move both instrument tips to their target poses"),
    ("Isaac-Lift-Needle-PSM", "dVRK PSM", "pick up the suture needle and lift it to the target"),
    ("Isaac-Lift-Block-PSM", "dVRK PSM", "pick up the block and lift it to the target"),
    ("Isaac-Handover-Needle-Dual-PSM", "2x dVRK PSM", "hand the needle from one instrument to the other"),
    ("Isaac-Handover-Block-Dual-PSM", "2x dVRK PSM", "hand the block from one instrument to the other"),
]
_VARIANTS = ["-v0", "-Play-v0", "-IK-Abs-v0", "-IK-Abs-Play-v0", "-IK-Rel-v0", "-IK-Rel-Play-v0"]


def _family(task: str):
    # Longest prefix first: "Isaac-Reach-Dual-PSM" also starts with "Isaac-Reach".
    for prefix, robot, text in sorted(_FAMILIES, key=lambda f: -len(f[0])):
        if task.startswith(prefix + "-"):
            return prefix, robot, text
    return None, "", ""


def _control(task: str) -> str:
    gripper = "+binary_gripper" if ("Lift" in task or "Handover" in task) else ""
    if "-IK-Rel-" in task:
        return "delta_ee_pose(6)" + gripper
    if "-IK-Abs-" in task:
        return "absolute_ee_pose(position+quaternion_wxyz)" + gripper
    return "joint_position" + gripper


class OrbitSurgicalBackend(SimulatorBackend):
    name = "orbit-surgical"

    def tasks(self) -> List[TaskInfo]:
        out = []
        for prefix, robot, text in _FAMILIES:
            for variant in _VARIANTS:
                out.append(TaskInfo(prefix + variant, robot, text, cameras=False, oracle=False))
        return out

    def make(
        self,
        task: str,
        device: str = "cuda:0",
        headless: bool = True,
        enable_cameras: Optional[bool] = None,
        named_observations: bool = True,
        success_term: bool = True,
        success_threshold: float = 0.02,
        use_fabric: bool = True,
        instruction: Optional[str] = None,
    ) -> SurgEnv:
        """Create an ORBIT-Surgical task (must run in ORBIT-Surgical's environment).

        ``named_observations`` asks Isaac Lab for one state entry per
        observation term instead of a single concatenated vector.
        ``success_term`` controls the Lift success termination described in
        the module docstring.
        """
        isaaclab.claim_single_env()
        namespace = isaaclab.lab_namespace("omni.isaac.lab")
        if enable_cameras is None:
            enable_cameras = "ECM" in task  # the ECM scene spawns a camera
        isaaclab.launch_app(
            namespace=namespace, headless=headless, enable_cameras=enable_cameras, device=device
        )
        # Everything below must be imported after the application has started.
        import gymnasium as gym

        importlib.import_module(namespace + "_tasks")
        try:
            importlib.import_module("orbit.surgical.tasks")  # registers the Isaac-* ids
        except ImportError as exc:
            raise SurgKitError("cannot import ORBIT-Surgical's tasks: {}".format(exc)) from None

        cfg = isaaclab.parse_env_cfg(namespace, task, device, use_fabric)
        if named_observations:
            cfg.observations.policy.concatenate_terms = False
        success = None
        if success_term and "Isaac-Lift-" in task:
            managers = importlib.import_module(namespace + ".managers")
            mdp = importlib.import_module("orbit.surgical.tasks.surgical.lift.mdp")
            cfg.terminations.object_reached_goal = managers.TerminationTermCfg(
                func=mdp.object_reached_goal, params={"threshold": float(success_threshold)}
            )
            success = isaaclab.termination_flag("object_reached_goal")

        _, robot, text = _family(task)
        return isaaclab.IsaacLabEnv(
            gym.make(task, cfg=cfg),
            env_id="orbit-surgical/" + task,
            simulator="orbit-surgical",
            task=task,
            control=_control(task),
            robot=robot,
            instruction=instruction if instruction is not None else text,
            success=success,
        )
