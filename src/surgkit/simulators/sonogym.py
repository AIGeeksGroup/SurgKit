"""Adapter for SonoGym (robotic ultrasound), https://sonogym.github.io.

Written against upstream commit ``e67be58`` (2025-12-03): Isaac Sim 4.5,
Isaac Lab 2.1, package ``spinal_surgery``.  SonoGym needs its assets and
ultrasound models downloaded separately; see ``docs/simulation.md``.

SonoGym differs from a typical Isaac Lab task in ways the adapter absorbs:

* **Settings live in YAML files that are read when the task module is
  imported**, not in the environment config.  The adapter therefore patches
  the YAML loader before the import (the technique used by the MAPS project's
  evaluation scripts) to apply ``patients``, ``us``, the headless switches and
  any ``overrides``.  Consequently these settings are fixed for the life of
  the process.
* The environments call ``wandb``; the adapter initialises it in disabled
  mode so that nothing is logged or uploaded.
* The ultrasound observation is a float image; it is multiplied by ``gain``
  and stored as ``images["ultrasound"]``.  For the surgery task, which
  observes a stack of slices, the slices are tiled side by side.
* **There is no success flag upstream** and episodes end only by time-out.
  The adapter reports the task errors as ``info["metrics"]``
  (``pos_err_mm`` and ``rot_err_deg`` for guidance, ``side_err_mm`` and
  safety flags for surgery, ``coverage`` for reconstruction where exposed).
  ``success`` is reported only if you pass thresholds, because any threshold
  is a choice of the study, not a property of the simulator.
* With the default yaw limit of 3.0 rad the guidance goal (3.14 rad) is
  unreachable; ``fix_yaw_limit=True`` (default) raises the limit to 3.5 rad.
"""

from __future__ import annotations

import importlib
import math
from typing import Any, Dict, List, Optional

import numpy as np

from ..errors import SurgKitError
from . import isaaclab
from .base import SimulatorBackend, SurgEnv, TaskInfo

_TASKS = {
    "Isaac-robot-US-guidance-v0": (
        "guidance",
        "KUKA LBR Med14 + ultrasound probe",
        "move the ultrasound probe to the standard view of the L4 vertebra",
        "probe_plane_delta(dx,dy,dyaw)",
    ),
    "Isaac-robot-US-guided-surgery-v0": (
        "surgery",
        "Franka FR3 + ultrasound probe, KUKA + drill",
        "insert the drill along the planned L4 pedicle trajectory under ultrasound guidance",
        "delta_tip_pose(dx,dy,dz,axis_angle)",
    ),
    "Isaac-robot-US-reconstruction-v0": (
        "reconstruction",
        "KUKA LBR Med14 + ultrasound probe",
        "sweep the ultrasound probe to cover the bone surface",
        "probe_surface_delta(x,z,x_angle,y_angle)",
    ),
}

#: Display gains that make the float ultrasound image fill the 8-bit range,
#: as used by the MAPS project (task kind, ultrasound mode) -> gain.
DEFAULT_GAIN = {
    ("guidance", "conv"): 1.0,
    ("guidance", "net"): 6.0,
    ("surgery", "conv"): 4.0,
    ("surgery", "net"): 8.0,
}

_patched = False
#: Ultrasound mode found in the task YAML files as they were loaded.
_loaded_us_mode: Dict[str, str] = {}


def _deep_update(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def patch_yaml(
    patients: Optional[List[str]],
    us: Optional[str],
    fix_yaw_limit: bool,
    overrides: Optional[Dict[str, Any]],
) -> None:
    """Make SonoGym's task YAML files load with our settings.  Call before importing it."""
    global _patched
    if _patched:
        return
    from ruamel.yaml import YAML

    original = YAML.load

    def load(self, stream, *args, **kwargs):
        data = original(self, stream, *args, **kwargs)
        name = getattr(stream, "name", "") or ""
        if isinstance(data, dict) and "robotic_US_" in name:
            sim = data.setdefault("sim", {})
            if patients:
                data.setdefault("patient", {})["id_list"] = list(patients)
            if us:
                sim["us"] = us
            # Both switches open plotting windows; a worker has no display.
            sim["vis_us"] = False
            sim["vis_seg_map"] = False
            if "if_record_traj" in data:
                data["if_record_traj"] = False
            if fix_yaw_limit and "robotic_US_guidance" in name and "patient_xz_range" in sim:
                limit = sim["patient_xz_range"][1]
                limit[2] = max(float(limit[2]), 3.5)
            if overrides:
                _deep_update(data, overrides)
            _loaded_us_mode["mode"] = str(sim.get("us", "net"))
        return data

    YAML.load = load
    _patched = True


def _ultrasound_image(raw: Any, kind: str, gain: float) -> Optional[np.ndarray]:
    """SonoGym's float ultrasound observation as an 8-bit image (H, W) or tiled (H, n*W)."""
    policy = raw["policy"] if isinstance(raw, dict) else raw
    if kind == "guidance":
        array = isaaclab.to_numpy(policy)[0]  # (1, H, W)
        frame = array[0]
    elif kind == "surgery":
        volume = isaaclab.to_numpy(policy["image"])[0]  # (slices, H, W)
        index = np.linspace(0, volume.shape[0] - 1, num=min(5, volume.shape[0])).round().astype(int)
        frame = np.concatenate([volume[i] for i in index], axis=1)
    else:
        return None
    return (np.clip(frame * gain, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _attr(unwrapped: Any, name: str) -> Optional[float]:
    value = getattr(unwrapped, name, None)
    if value is None:
        return None
    try:
        return float(isaaclab.to_numpy(value).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return None


def _guidance_metrics(unwrapped: Any) -> Dict[str, float]:
    current = getattr(unwrapped, "cur_cmd_pose", None)
    goal = getattr(unwrapped, "goal_cmd_pose", None)
    if current is None or goal is None:
        return {}
    current = isaaclab.to_numpy(current)[0]
    goal = isaaclab.to_numpy(goal)[0]
    resolution = float(getattr(getattr(unwrapped, "US_slicer", None), "label_res", float("nan")))
    return {
        # Command poses are in label-map voxels; label_res converts to metres.
        "pos_err_mm": float(np.linalg.norm(current[:2] - goal[:2])) * resolution * 1000.0,
        "rot_err_deg": abs(float(current[2] - goal[2])) * 180.0 / math.pi,
    }


def _surgery_metrics(unwrapped: Any) -> Dict[str, float]:
    out = {}
    side = _attr(unwrapped, "tip_to_traj_dist")
    if side is not None:
        out["side_err_mm"] = side * 1000.0
    for name, key, scale in (("insert_err", "insert_err_mm", 1000.0), ("angle", "rot_err_deg", 1.0)):
        value = _attr(unwrapped, name)
        if value is not None:
            out[key] = value * scale
    extras = getattr(unwrapped, "extras", {}) or {}
    if "cost" in extras:
        out["unsafe"] = float(isaaclab.to_numpy(extras["cost"]).reshape(-1)[0])
    return out


class SonoGymBackend(SimulatorBackend):
    name = "sonogym"

    def tasks(self) -> List[TaskInfo]:
        return [
            TaskInfo(task, robot, text, cameras=(kind != "reconstruction"), oracle=False)
            for task, (kind, robot, text, _) in _TASKS.items()
        ]

    def make(
        self,
        task: str,
        us: Optional[str] = None,
        patients: Optional[List[str]] = None,
        gain: Optional[float] = None,
        device: str = "cuda:0",
        headless: bool = True,
        fix_yaw_limit: bool = True,
        overrides: Optional[Dict[str, Any]] = None,
        success_thresholds: Optional[Dict[str, float]] = None,
        instruction: Optional[str] = None,
    ) -> SurgEnv:
        """Create a SonoGym task (must run in SonoGym's environment).

        ``us`` selects the ultrasound simulation: ``"conv"`` (model based) or
        ``"net"`` (learned, needs the downloaded models); ``None`` keeps the
        YAML default.  ``patients`` is a list of patient ids such as
        ``["s0010"]``.  ``overrides`` is merged into every task YAML.
        ``success_thresholds`` maps metric names to upper bounds, for example
        ``{"pos_err_mm": 5.0, "rot_err_deg": 5.0}``; success is then "all
        listed metrics are below their bounds".
        """
        if task not in _TASKS:
            raise SurgKitError(
                "SonoGym has no task {!r}; tasks: {}".format(task, ", ".join(_TASKS))
            )
        kind, robot, text, control = _TASKS[task]
        isaaclab.claim_single_env()
        namespace = isaaclab.lab_namespace("isaaclab")
        isaaclab.launch_app(namespace=namespace, headless=headless, device=device)
        # Everything below must be imported after the application has started.
        import gymnasium as gym
        import wandb

        wandb.init(mode="disabled")  # the environments call wandb.init()/wandb.log()
        patch_yaml(patients, us, fix_yaw_limit, overrides)
        importlib.import_module(namespace + "_tasks")
        try:
            importlib.import_module("spinal_surgery")  # registers Isaac-robot-US-*
        except ImportError as exc:
            raise SurgKitError("cannot import SonoGym (package spinal_surgery): {}".format(exc)) from None

        cfg = isaaclab.parse_env_cfg(namespace, task, device, True)
        gym_env = gym.make(task, cfg=cfg)
        mode = us or _loaded_us_mode.get("mode", "net")
        image_gain = float(gain if gain is not None else DEFAULT_GAIN.get((kind, mode), 1.0))

        def observe(raw: Any, env: Any):
            images: Dict[str, Any] = {}
            state: Dict[str, Any] = {}
            frame = _ultrasound_image(raw, kind, image_gain)
            if frame is not None:
                images["ultrasound"] = frame
            policy = raw["policy"] if isinstance(raw, dict) else raw
            if isinstance(policy, dict):
                for name, value in policy.items():
                    if name in ("image", "reconstruction"):
                        continue
                    state[name] = isaaclab.to_numpy(value)[0]
                if "reconstruction" in policy:
                    volume = isaaclab.to_numpy(policy["reconstruction"])
                    state["reconstruction"] = volume.reshape(-1)
            return images, state

        metrics = {"guidance": _guidance_metrics, "surgery": _surgery_metrics}.get(kind)
        success = None
        if success_thresholds and metrics is not None:
            bounds = dict(success_thresholds)

            def success(env: Any) -> Optional[bool]:
                values = metrics(env)
                if any(name not in values for name in bounds):
                    return None
                return all(values[name] <= limit for name, limit in bounds.items())

        return isaaclab.IsaacLabEnv(
            gym_env,
            env_id="sonogym/" + task,
            simulator="sonogym",
            task=task,
            control=control,
            robot=robot,
            instruction=instruction if instruction is not None else text,
            observe=observe,
            success=success,
            metrics=metrics,
            render_camera="ultrasound",
            action_description="scaled and clamped by SonoGym; see the task YAML's action section",
        )
