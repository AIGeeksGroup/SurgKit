"""Adapter for Isaac for Healthcare workflows, https://isaac-for-healthcare.github.io.

Written against ``i4h-workflows`` v0.10.0 (commit ``4759a58``, 2026-12-16):
Isaac Sim 6.2, Isaac Lab 3.0 and Isaac Lab Arena, Python 3.12.  In this
release a task is a *scene* of the ``i4h_arena`` package (the older
``robotic_surgery`` / ``robotic_ultrasound`` trees were removed in 0.8.0), and
the task id used here is the scene name, for example
``i4h/panda_phantom`` for the liver ultrasound scan.

**Status: experimental.**  The adapter follows the boot sequence of upstream's
own scripts (``rl/i4h_rl/sim_server.py`` and
``scripts/validate_tablecloth_stack.py``) but has not yet been run against an
installation.  Things to know:

* i4h scenes read their options as attributes of an ``argparse.Namespace``
  and fail on a missing one.  The adapter supplies the attributes those two
  scripts set; pass anything else a scene needs through ``scene_args``.
* Success is read from the scene's ``success`` termination term; scenes
  without one (``three_psm_chole``) report no success.
* ``liver_reach_retract`` needs pre-generated snapshots and the
  ``I4H_LIVER_SNAPSHOTS`` environment variable (see upstream's docs); set it
  through ``env = { ... }`` in the SurgKit config.
* Upstream states that results are not reproducible across runs or hosts at a
  fixed seed.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

from ..errors import SurgKitError
from . import isaaclab
from .base import SimulatorBackend, SurgEnv, TaskInfo

# scene name -> (robot, instruction, has cameras, needs the Newton physics preset)
_SCENES = {
    "three_psm_chole": ("3x dVRK PSM", "perform the cholecystectomy step with three instruments", False, True),
    "liver_reach_retract": ("laparoscopic grasper", "reach the liver and retract it", False, True),
    "panda_phantom": ("Franka Panda + ultrasound probe", "perform a liver ultrasound", True, False),
    "ultrasound_probe_reach": ("Franka Panda + ultrasound probe", "move the ultrasound probe to the target pose", True, False),
    "endoluminal_navigation": ("catheter + C-arm", "navigate the catheter to the target vessel", True, True),
    "endoluminal_navigation_arm": ("Franka Panda + catheter", "navigate the catheter to the target vessel", True, True),
    "endoluminal_aorta_fluoroscopy": ("catheter", "advance the catheter through the aorta under fluoroscopy", True, True),
    "soarm_scissors": ("SO-ARM101", "pick up the surgical scissors and place them in the tray", True, False),
    "g1_trocar": ("Unitree G1 + dexterous hands", "assemble the trocar", True, False),
    "g1_cart": ("Unitree G1", "push the cart to the target", True, False),
    "g1_tray": ("Unitree G1", "carry the tray to the target", True, False),
    "g1_tablecloth": ("Unitree G1", "spread the tablecloth", True, True),
    "h2_tablecloth": ("Unitree H2", "spread the tablecloth", True, True),
}


class I4HBackend(SimulatorBackend):
    name = "i4h"

    def tasks(self) -> List[TaskInfo]:
        return [
            TaskInfo(scene, robot, text, cameras=cameras, oracle=False)
            for scene, (robot, text, cameras, _) in _SCENES.items()
        ]

    def make(
        self,
        task: str,
        device: str = "cuda:0",
        headless: bool = True,
        cameras: bool = True,
        seed: Optional[int] = None,
        scene_args: Optional[Dict[str, Any]] = None,
        success_term: str = "success",
        instruction: Optional[str] = None,
    ) -> SurgEnv:
        """Create an i4h scene (must run in the ``arena`` environment of i4h-workflows)."""
        isaaclab.claim_single_env()
        try:
            from i4h_arena.scenes.base import (  # safe before Isaac Sim starts
                load_scene,
                scene_specs,
            )
        except ImportError as exc:
            raise SurgKitError("cannot import i4h_arena: {}".format(exc)) from None
        specs = scene_specs()
        if task not in specs:
            raise SurgKitError(
                "i4h has no scene {!r}; scenes: {}".format(task, ", ".join(sorted(specs)))
            )
        robot, text, _, newton = _SCENES.get(task, ("", "", True, False))
        args = argparse.Namespace(
            num_envs=1,
            seed=seed,
            headless=headless,
            device=device,
            enable_cameras=False,  # configure_args turns it on if the scene has cameras
            no_cameras=not cameras,
            xr=False,
            solve_relations=False,
            disable_fabric=False,
            episode_steps=None,
            presets="newton" if newton else None,
        )
        for name, value in (scene_args or {}).items():
            setattr(args, name, value)

        scene = load_scene(task, args, register_assets=False)
        scene.configure_args(args)  # must precede the launch: sets cameras, physics preset, IK mode
        isaaclab.launch_app(args, namespace="isaaclab")
        # Everything below must be imported after the application has started.
        import gymnasium as gym

        scene.register_assets()

        def without_recorders(cfg: Any) -> Any:
            cfg.recorders = None  # otherwise every reset is exported to /tmp
            return cfg

        gym_id, cfg = scene.gym_spec(config_transform=without_recorders)
        render_mode = "rgb_array" if getattr(args, "enable_cameras", False) else None
        gym_env = gym.make(gym_id, cfg=cfg, render_mode=render_mode)

        spec = specs[task]
        return isaaclab.IsaacLabEnv(
            gym_env,
            env_id="i4h/" + task,
            simulator="i4h",
            task=task,
            control=str(getattr(spec, "action_space", "unspecified")),
            robot=robot or str(getattr(spec, "embodiment", "")),
            instruction=instruction if instruction is not None else text,
            success=isaaclab.termination_flag(success_term) if success_term else None,
            max_episode_steps=getattr(spec, "max_steps", None),
        )
