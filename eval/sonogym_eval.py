#!/usr/bin/env python
"""Shared closed-loop SonoGym evaluation runner for Task 1 (guidance) and Task 3 (surgery).

Runs on AutoDL RTX 4090 D inside the `sg6` environment (`source /root/autodl-tmp/.autodl/work/env6.sh`).
Enforces one identical evaluation protocol across all methods (Expert, ACT, Diffusion, GR00T-H, MAPS):
  - Settings matching paper Tables 1 & 2:
      mb_idt: conv US, P5 (s0015, s0028, s0029, s0034, s0038)
      mb_odt: conv US, P1 (s0010)
      lb_idt: net US,  P5, 4 training Pix2Pix models (models/pix2pix_rand_down_up{,_2,_3,_4}.pth)
      lb_odt: net US,  P5, unseen 5th Pix2Pix model  (models/pix2pix_rand_down_up_5.pth)
  - 100 trials, fixed seed=10000, 60 Hz steps: 300 (Task 1) / 420 (Task 3)
  - Same `yaw_max=3.5` guidance patch, US gains, and fixed TPV/wrist cameras as `rollout_sim.py`
  - Exact Copy-EEF (30 Hz 7D `eef_pose` target) -> SonoGym 60 Hz action conversion
"""
import argparse
import io
import json
import os
import time
from typing import Callable

import cv2
import numpy as np

P5 = ["s0015", "s0028", "s0029", "s0034", "s0038"]
P1 = ["s0010"]

LB_IDT_MODELS = [
    "models/pix2pix_rand_down_up.pth",
    "models/pix2pix_rand_down_up_2.pth",
    "models/pix2pix_rand_down_up_3.pth",
    "models/pix2pix_rand_down_up_4.pth",
]
LB_ODT_MODELS = ["models/pix2pix_rand_down_up_5.pth"]

SETTINGS = {
    "mb_idt": {"us": "conv", "patients": P5, "us_models": []},
    "mb_odt": {"us": "conv", "patients": P1, "us_models": []},
    "lb_idt": {"us": "net", "patients": P5, "us_models": LB_IDT_MODELS},
    "lb_odt": {"us": "net", "patients": P5, "us_models": LB_ODT_MODELS},
}

DEFAULT_US_GAIN = {
    ("guidance", "conv"): 1.0,
    ("guidance", "net"): 6.0,
    ("surgery", "conv"): 4.0,
    ("surgery", "net"): 8.0,
}

DEFAULT_STEPS = {"guidance": 300, "surgery": 420}

TASK_TEXT = {
    "guidance": "Navigate the ultrasound probe to the transverse L4 lumbar vertebra plane.",
    "surgery": "Guide the surgical drill safely along the L4 pedicle trajectory to the target.",
}


def add_common_eval_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--task", choices=["guidance", "surgery"], required=True)
    ap.add_argument("--setting", choices=list(SETTINGS.keys()), required=True)
    ap.add_argument("--num_trials", type=int, default=100)
    ap.add_argument("--num_envs", type=int, default=20)
    ap.add_argument("--max_steps", type=int, default=0, help="0 -> 300 (guidance) / 420 (surgery) at 60 Hz")
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--us_gain", type=float, default=0.0, help="0 -> auto per (task, us_mode)")
    ap.add_argument("--cam_w", type=int, default=640)
    ap.add_argument("--cam_h", type=int, default=480)
    ap.add_argument("--cam_dist", type=float, default=1.35)
    ap.add_argument("--cam_elev", type=float, default=0.58)
    ap.add_argument("--wrist_focal", type=float, default=16.0)
    ap.add_argument("--out", required=True, help="Output JSON path")
    return ap


def _patch_yaml(patients: list[str], us_mode: str, us_models: list[str]) -> None:
    from ruamel.yaml import YAML

    orig = YAML.load

    def load(self, stream, *a, **k):
        d = orig(self, stream, *a, **k)
        nm = getattr(stream, "name", "") or ""
        if isinstance(d, dict) and "robotic_US_" in nm:
            d.setdefault("patient", {})["id_list"] = patients
            d.setdefault("sim", {})["us"] = us_mode
            d["sim"]["vis_us"] = False
            d["sim"]["vis_seg_map"] = False
            if "robotic_US_guidance" in nm and "patient_xz_range" in d["sim"]:
                d["sim"]["patient_xz_range"][1][2] = max(float(d["sim"]["patient_xz_range"][1][2]), 3.5)
        elif isinstance(d, dict) and "us_generative_cfg" in nm and us_models:
            d["model_path"] = us_models
        return d

    YAML.load = load


def _look_at_xyzw(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """World convention (+X forward, +Z up) -> (x, y, z, w) quaternion."""
    f = np.asarray(target, np.float64) - np.asarray(pos, np.float64)
    f /= np.linalg.norm(f) + 1e-12
    u = np.asarray(up, np.float64)
    if abs(np.dot(u, f)) > 0.98:
        u = np.array([0.0, 1.0, 0.0])
    z = u - (u @ f) * f
    z /= np.linalg.norm(z) + 1e-12
    y = np.cross(z, f)
    m = np.stack([f, y, z], axis=1)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw, qx, qy, qz = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw, qx, qy, qz = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw, qx, qy, qz = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return np.array([qx, qy, qz, qw], dtype=np.float32)


def extract_us_rgb_uint8(task: str, us_gain: float, obs: dict) -> np.ndarray:
    """Return `(N, H, W, 3)` uint8 ultrasound RGB matching `build_lerobot_v2.py`."""
    if task == "guidance":
        arr = obs["policy"].detach().cpu().numpy() * us_gain  # (N, 1, H, W)
        u8 = (np.clip(arr[:, 0], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        return np.repeat(u8[..., None], 3, axis=-1)
    vol = obs["policy"]["image"].detach().cpu().numpy() * us_gain  # (N, 25|5, H, W)
    vol = (np.clip(vol, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if vol.shape[1] == 25:
        slices = [vol[:, 5 * k : 5 * (k + 1) : 2].transpose(0, 2, 3, 1) for k in range(5)]
    else:
        slices = [np.repeat(vol[:, k : k + 1].transpose(0, 2, 3, 1), 3, axis=-1) for k in range(5)]
    strips = np.concatenate(slices, axis=2)  # (N, H, 5*W, 3)
    h, w = strips.shape[1] * 2, strips.shape[2] * 2
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in strips], axis=0)


def extract_sonogym_us_slices(task: str, us_mode: str, obs: dict) -> dict:
    """Return SonoGym-native US tensors matching `workflows/lerobot/play_lerobot_*.py`."""
    import torch

    if task == "guidance":
        img = obs["policy"] * (6.0 if us_mode == "net" else 1.0)
        return {
            "observation.images": img.repeat(1, 3, 1, 1),
            "observation.state": torch.zeros((img.shape[0], 2), device=img.device),
        }
    video = torch.clamp(obs["policy"]["image"], 0.0, 1.0)
    state = torch.cat((obs["policy"]["pos"], obs["policy"]["quat"]), dim=-1)
    if us_mode == "net":
        out = {f"observation.images.slice_{k}": video[:, k : k + 1].repeat(1, 3, 1, 1) for k in range(5)}
    else:
        out = {f"observation.images.slice_{k}": video[:, 5 * k : 5 * (k + 1) : 2] for k in range(5)}
    out["observation.state"] = state
    return out


def extract_multimodal_obs(task: str, env, obs: dict, cam_ctx: dict, us_gain: float) -> dict:
    """Return GR00T-H/MAPS observation dict: video (N,1,H,W,3) uint8, state (N,1,D) f32, language."""
    import torch
    from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

    if task == "guidance":
        ee_w = env.robot.data.body_state_w[:, env.robot_entity_cfg.body_ids[-1], 0:7]
    else:
        env.get_drill_ee_pose_b()
        ee_w = env.drill_ee_pose_w
    w_pos, w_quat = combine_frame_transforms(ee_w[:, 0:3], ee_w[:, 3:7], cam_ctx["wrist_off_t"], cam_ctx["wrist_q_t"])
    cam_ctx["wrist_cam"].set_world_poses(positions=w_pos, orientations=w_quat, convention="world")

    env.sim.render()
    cam_ctx["tpv_cam"].update(0.0)
    cam_ctx["wrist_cam"].update(0.0)
    tpv = cam_ctx["tpv_cam"].data.output["rgb"].detach().cpu().numpy()  # (N, H, W, 3) uint8
    wrist = cam_ctx["wrist_cam"].data.output["rgb"].detach().cpu().numpy()
    us = extract_us_rgb_uint8(task, us_gain, obs)

    if task == "guidance":
        wb = env.robot.data.root_link_state_w[:, 0:7]
        ee_p, ee_q = subtract_frame_transforms(wb[:, 0:3], wb[:, 3:7], ee_w[:, 0:3], ee_w[:, 3:7])
        eef = torch.cat([ee_p, ee_q], dim=-1).detach().cpu().numpy().astype(np.float32)
        jp = env.robot.data.joint_pos[:, env.robot_entity_cfg.joint_ids].detach().cpu().numpy().astype(np.float32)
        state = {"joint_angles": jp[:, None, :], "eef_pose": eef[:, None, :]}
    else:
        tip_p, tip_q = combine_frame_transforms(
            env.drill_ee_pos_b, env.drill_ee_quat_b, env.drill_to_tip_pos, env.drill_to_tip_quat
        )
        eef = torch.cat([tip_p, tip_q], dim=-1).detach().cpu().numpy().astype(np.float32)
        jp = env.robot_drill.data.joint_pos[:, env.robot_drill_entity_cfg.joint_ids].detach().cpu().numpy().astype(np.float32)
        ts = torch.cat([obs["policy"]["pos"], obs["policy"]["quat"]], dim=-1).detach().cpu().numpy().astype(np.float32)
        state = {"joint_angles": jp[:, None, :], "task_state": ts[:, None, :], "eef_pose": eef[:, None, :]}

    n = env.num_envs
    return {
        "video": {
            "tpv_camera": tpv[:, None, ...],
            "wrist_camera": wrist[:, None, ...],
            "ultrasound": us[:, None, ...],
        },
        "state": state,
        "language": {"task": [[TASK_TEXT[task]] for _ in range(n)]},
    }


def quat_xyzw_to_rotvec(q):
    """Convert unit quaternion `(..., 4)` in `xyzw` order to shortest-arc axis-angle `(..., 3)`."""
    import torch

    v = q[..., :3]
    w = q[..., 3:4]
    sign = torch.where(w < 0.0, -1.0, 1.0)
    v = v * sign
    w = w * sign
    sin_half = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, w.clamp_min(1e-8))
    return torch.where(sin_half > 1e-6, v / sin_half.clamp_min(1e-6) * angle, 2.0 * v)


def eef_pose_to_sonogym_action(task: str, env, target_eef_b):
    """Convert desired 7D base-frame `eef_pose` (`[x,y,z,qx,qy,qz,qw]`) to SonoGym 60 Hz action."""
    import torch
    from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat, subtract_frame_transforms

    if not isinstance(target_eef_b, torch.Tensor):
        target_eef_b = torch.as_tensor(target_eef_b, dtype=torch.float32, device=env.sim.device)
    else:
        target_eef_b = target_eef_b.to(device=env.sim.device, dtype=torch.float32)

    if task == "guidance":
        wb = env.robot.data.root_link_state_w[:, 0:7]
        t_ee_w_p, t_ee_w_q = combine_frame_transforms(
            wb[:, 0:3], wb[:, 3:7], target_eef_b[:, 0:3], target_eef_b[:, 3:7]
        )
        t_h_p, t_h_q = subtract_frame_transforms(env.world_to_human_pos, env.world_to_human_rot, t_ee_w_p, t_ee_w_q)
        target_cmd = env.gt_motion_generator.human_cmd_state_from_ee_pose(t_h_p, t_h_q)
        cur_cmd = env.US_slicer.current_x_z_x_angle_cmd
        dxz = target_cmd[:, 0:2] - cur_cmd[:, 0:2]
        da = target_cmd[:, 2] - cur_cmd[:, 2]
        da = torch.atan2(torch.sin(da), torch.cos(da))

        h_ee_p, h_ee_q = subtract_frame_transforms(
            env.world_to_human_pos, env.world_to_human_rot, env.US_ee_pose_w[:, 0:3], env.US_ee_pose_w[:, 3:7]
        )
        id_q = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=env.sim.device).repeat(env.num_envs, 1)
        _, ee_to_h_q = subtract_frame_transforms(h_ee_p, h_ee_q, torch.zeros_like(h_ee_p), id_q)
        rot_m = matrix_from_quat(ee_to_h_q)
        diff_pos = torch.stack([dxz[:, 0], torch.zeros_like(dxz[:, 0]), dxz[:, 1]], dim=-1)
        ee_diff = torch.bmm(rot_m, diff_pos.unsqueeze(-1)).squeeze(-1)
        raw_cmd = torch.stack([ee_diff[:, 0], ee_diff[:, 1], da], dim=-1)
        lim = env.max_action / env.action_scale
        return torch.clamp(raw_cmd / env.action_scale, -lim, lim)

    env.get_drill_ee_pose_b()
    cur_tip_p, cur_tip_q = combine_frame_transforms(
        env.drill_ee_pos_b, env.drill_ee_quat_b, env.drill_to_tip_pos, env.drill_to_tip_quat
    )
    rel_p, rel_q = subtract_frame_transforms(cur_tip_p, cur_tip_q, target_eef_b[:, 0:3], target_eef_b[:, 3:7])
    delta = torch.cat([rel_p, quat_xyzw_to_rotvec(rel_q)], dim=-1)
    env.get_traj_to_tip_state()
    safe_close = (
        (env.tip_pos_along_traj > -env.safe_height)
        & (env.tip_to_traj_dist < env.vertebra_viewer.traj_radius + 0.002)
        & (env.tip_pos_along_traj < env.vertebra_viewer.traj_half_length)
    )
    # Compensate SonoGym's 0.2x safe_close damping while keeping clamp(min_action, max_action)
    delta[safe_close, 0:2] *= 5.0
    delta[safe_close, 3:6] *= 5.0
    return torch.clamp(delta / env.action_scale, env.min_action / env.action_scale, env.max_action / env.action_scale)


class ZmqPolicyClient:
    """Minimal ZMQ/msgpack client wire-compatible with `gr00t.policy.server_client.PolicyServer`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_ms: int = 60000):
        import msgpack
        import zmq

        self._msgpack = msgpack
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self._sock.connect(f"tcp://{host}:{port}")

    @staticmethod
    def _encode(obj):
        if isinstance(obj, np.ndarray):
            buf = io.BytesIO()
            np.save(buf, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
        return obj

    @staticmethod
    def _decode(obj):
        if isinstance(obj, dict) and "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj

    def call(self, endpoint: str, data: dict | None = None):
        req = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        self._sock.send(self._msgpack.packb(req, default=self._encode))
        resp = self._msgpack.unpackb(self._sock.recv(), object_hook=self._decode)
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"PolicyServer error ({endpoint}): {resp['error']}")
        return resp

    def ping(self) -> dict:
        return self.call("ping")

    def reset(self) -> dict:
        return self.call("reset", {"options": None})

    def get_action(self, observation: dict) -> tuple[dict, dict]:
        resp = self.call("get_action", {"observation": observation, "options": None})
        return resp[0], resp[1]

    def close(self) -> None:
        self._sock.close()
        self._ctx.term()


def summarize_records(task: str, setting: str, patients: list[str], num_trials: int, seed: int, records: dict) -> dict:
    summary = {
        "task": task,
        "setting": setting,
        "patients": patients,
        "num_trials": num_trials,
        "seed": seed,
        "by_step": {},
    }
    for s, rows in records.items():
        keys = [k for k in rows[0] if k != "patient"]
        stats = {}
        for k in keys:
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            stats[k] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "std_pop": float(vals.std(ddof=0)),
                "median": float(np.median(vals)),
                "p95": float(np.percentile(vals, 95)),
                "max": float(vals.max()),
            }
        summary["by_step"][str(s)] = stats
    return summary


def format_table_row(task: str, summary: dict, step: int | None = None) -> str:
    step = step or DEFAULT_STEPS[task]
    st = summary["by_step"][str(step)]
    if task == "guidance":
        return (
            f"Pos Err: {st['pos_err_mm']['mean']:.2f} ± {st['pos_err_mm']['std']:.2f} mm | "
            f"Rot Err: {st['rot_err_deg']['mean']:.2f} ± {st['rot_err_deg']['std']:.2f} deg"
        )
    return (
        f"Side Err: {st['side_err_mm']['mean']:.2f} ± {st['side_err_mm']['std']:.2f} mm | "
        f"Insert Err: {st['insert_err_mm']['mean']:.2f} ± {st['insert_err_mm']['std']:.2f} mm | "
        f"Rot Err: {st['rot_err_deg']['mean']:.2f} ± {st['rot_err_deg']['std']:.2f} deg | "
        f"Safe Ratio: {st['safe_ratio_pct']['mean']:.1f} ± {st['safe_ratio_pct']['std']:.1f} %"
    )


def _setup_cameras(task: str, env, args) -> dict:
    import torch
    from isaaclab.utils.math import matrix_from_quat

    if task == "guidance":
        saved_cmd = env.US_slicer.current_x_z_x_angle_cmd.clone()
        env.US_slicer.current_x_z_x_angle_cmd = env.goal_cmd_pose.clone()
        w_ee_p, w_ee_q = env.US_slicer.compute_world_ee_pose_from_cmd(env.world_to_human_pos, env.world_to_human_rot)
        env.US_slicer.current_x_z_x_angle_cmd = saved_cmd
        w_ee_r = matrix_from_quat(w_ee_q)
        targets_w = (w_ee_p + w_ee_r[:, :, 2] * env.US_slicer.height).cpu().numpy()

    cam_pos, cam_quat = [], []
    for j in range(env.num_envs):
        if task == "guidance":
            target = targets_w[j]
            base_xy = env.robot.data.root_link_state_w[j, :2].cpu().numpy()
            away = target[:2] - base_xy
            away = away / (np.linalg.norm(away) + 1e-9)
            hor = np.array([away[0], away[1], 0.0], dtype=np.float64)
        else:
            rh = matrix_from_quat(env.world_to_human_rot[j : j + 1])[0]
            target = (rh @ env.vertebra_viewer.human_to_traj_pos[j] + env.world_to_human_pos[j]).cpu().numpy()
            # Fixed +X open-side azimuth (FR3 at -Y, KUKA drill at +Y) matching rollout_sim.py
            hor = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        pos = target + args.cam_dist * (np.cos(args.cam_elev) * hor + np.sin(args.cam_elev) * np.array([0.0, 0.0, 1.0]))
        cam_pos.append(pos)
        cam_quat.append(_look_at_xyzw(pos, target))

    tpv_cam = env.scene["tpv_camera"]
    wrist_cam = env.scene["wrist_camera"]
    tpv_cam.set_world_poses(
        positions=torch.tensor(np.stack(cam_pos), dtype=torch.float32, device=env.sim.device),
        orientations=torch.tensor(np.stack(cam_quat), dtype=torch.float32, device=env.sim.device),
        convention="world",
    )

    if task == "guidance":
        probe_h = float(env.US_slicer.height)
        wrist_local_pos = [0.0, -0.14, -0.04]
        wrist_local_target = [0.0, 0.0, probe_h + 0.02]
        wrist_local_up = [0.0, 0.0, -1.0]
    else:
        wrist_local_pos = [0.0, -0.16, 0.14]
        wrist_local_target = [0.0, 0.0, -0.08]
        wrist_local_up = [0.0, 0.0, 1.0]
    wrist_off_t = torch.tensor(wrist_local_pos, dtype=torch.float32, device=env.sim.device).repeat(env.num_envs, 1)
    wrist_q_t = torch.tensor(
        _look_at_xyzw(wrist_local_pos, wrist_local_target, wrist_local_up), dtype=torch.float32, device=env.sim.device
    ).repeat(env.num_envs, 1)
    return {"tpv_cam": tpv_cam, "wrist_cam": wrist_cam, "wrist_off_t": wrist_off_t, "wrist_q_t": wrist_q_t}


def run_eval(
    args,
    policy_factory: Callable,
    *,
    method_name: str,
    need_cameras: bool,
    checkpoints: list[int] | None = None,
) -> dict:
    """Run standardized 100-trial closed-loop evaluation.

    `policy_factory(env, us_mode, us_gain, cam_ctx)` must return an object with:
      - `reset()` (called at start of each trial batch)
      - `get_action(step, obs, info, env, cam_ctx)` -> 60 Hz SonoGym action tensor `(N, 3|6)`
      - optional `close()`
    """
    spec = SETTINGS[args.setting]
    patients, us_mode, us_models = spec["patients"], spec["us"], spec["us_models"]
    assert args.num_trials % args.num_envs == 0, f"num_trials={args.num_trials} must divide num_envs={args.num_envs}"
    assert args.num_envs % len(patients) == 0, f"num_envs={args.num_envs} must divide len(patients)={len(patients)}"

    primary_steps = args.max_steps or DEFAULT_STEPS[args.task]
    if checkpoints is None:
        checkpoints = [primary_steps] if args.task == "guidance" else sorted({s for s in (300, 420, primary_steps) if s <= primary_steps})
    max_steps = max(checkpoints)
    us_gain = args.us_gain if args.us_gain > 0 else DEFAULT_US_GAIN[(args.task, us_mode)]
    _patch_yaml(patients, us_mode, us_models)

    from isaaclab.app import AppLauncher

    al_ap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(al_ap)
    al_args, _ = al_ap.parse_known_args([])
    al_args.device = "cuda:0"
    al_args.headless = True
    al_args.enable_cameras = need_cameras
    app = AppLauncher(al_args).app

    import torch
    import spinal_surgery  # noqa: F401
    from spinal_surgery.compat import isaaclab3_compat

    isaaclab3_compat.install()
    if args.task == "guidance":
        from spinal_surgery.tasks.robot_US_guidance import robotic_US_guidance as TM
    else:
        from spinal_surgery.tasks.robot_US_guided_surgery import robotic_US_guided_surgery as TM
    isaaclab3_compat.fix_task_module_quats(TM)

    cls = TM.roboticUSEnv if args.task == "guidance" else TM.roboticUSGuidedSurgeryEnv
    cfg = TM.roboticUSEnvCfg() if args.task == "guidance" else TM.roboticUSGuidedSurgeryCfg()
    cfg.num_envs = args.num_envs
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.episode_length_s = float(max_steps + 20) * cfg.sim.dt * cfg.decimation

    if need_cameras:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCamera, TiledCameraCfg

        cam_cfg = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/tpv_camera",
            offset=TiledCameraCfg.OffsetCfg(pos=(1.0, 1.0, 1.5), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.02, 30.0)
            ),
            data_types=["rgb"],
            width=args.cam_w,
            height=args.cam_h,
        )
        wrist_cam_cfg = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/wrist_camera",
            offset=TiledCameraCfg.OffsetCfg(pos=(1.0, 1.0, 1.5), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=args.wrist_focal, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.01, 10.0)
            ),
            data_types=["rgb"],
            width=args.cam_w,
            height=args.cam_h,
        )
        orig_setup = cls._setup_scene

        def _setup_with_cam(self):
            orig_setup(self)
            self.tpv_camera = TiledCamera(cam_cfg)
            self.scene.sensors["tpv_camera"] = self.tpv_camera
            self.wrist_camera = TiledCamera(wrist_cam_cfg)
            self.scene.sensors["wrist_camera"] = self.wrist_camera

        cls._setup_scene = _setup_with_cam
        env = cls(cfg)
        cls._setup_scene = orig_setup
    else:
        env = cls(cfg)

    zero_act = torch.zeros((env.num_envs, 3 if args.task == "guidance" else 6), device=env.sim.device)
    records = {s: [] for s in checkpoints}
    n_batches = args.num_trials // args.num_envs
    cam_ctx = None
    policy = None
    init_human_state = None
    t0 = time.time()

    for b in range(n_batches):
        if init_human_state is not None:
            env.human.write_root_state_to_sim(init_human_state)
        obs, info = env.reset()
        obs, _, _, _, info = env.step(zero_act)
        if b == 0:
            if args.task == "surgery":
                init_human_state = env.human.data.root_state_w.clone()
                init_human_state[:, 7:] = 0.0
            if us_mode == "net":
                env.US_slicer.us_sim.step = 0
                env.US_slicer.slice_US(
                    env.world_to_human_pos, env.world_to_human_rot, env.US_ee_pose_w[:, :3], env.US_ee_pose_w[:, 3:7]
                )
                obs = env._get_observations()
            if need_cameras:
                cam_ctx = _setup_cameras(args.task, env, args)
            policy = policy_factory(env, us_mode, us_gain, cam_ctx)

        policy.reset()
        unsafe_tol = torch.zeros(env.num_envs, device=env.sim.device)
        unsafe_strict = torch.zeros(env.num_envs, device=env.sim.device)
        ever_unsafe_tol = torch.zeros(env.num_envs, dtype=torch.bool, device=env.sim.device)

        for step in range(1, max_steps + 1):
            act = policy.get_action(step - 1, obs, info, env, cam_ctx)
            obs, _, _, _, info = env.step(act)
            if args.task == "surgery":
                crit = env.tip_pos_along_traj > -env.safe_height
                safe_tol = (
                    crit
                    & (env.tip_to_traj_dist < env.vertebra_viewer.traj_radius + 0.002)
                    & (env.tip_pos_along_traj <= env.vertebra_viewer.traj_half_length + 1e-3)
                )
                safe_strict = (
                    crit
                    & (env.tip_to_traj_dist < env.vertebra_viewer.traj_radius + 0.002)
                    & (env.tip_pos_along_traj < env.vertebra_viewer.traj_half_length)
                )
                u_tol = crit & ~safe_tol
                unsafe_tol += u_tol.float()
                unsafe_strict += (crit & ~safe_strict).float()
                ever_unsafe_tol |= u_tol

            if step in records:
                for j in range(env.num_envs):
                    pt = patients[j % len(patients)]
                    if args.task == "guidance":
                        pos_mm = float(
                            torch.norm(env.cur_cmd_pose[j, :2] - env.goal_cmd_pose[j, :2]).item()
                            * env.US_slicer.label_res
                            * 1000.0
                        )
                        rot_deg = float(torch.abs(env.cur_cmd_pose[j, 2] - env.goal_cmd_pose[j, 2]).item() * 180.0 / np.pi)
                        records[step].append({"patient": pt, "pos_err_mm": pos_mm, "rot_err_deg": rot_deg})
                    else:
                        records[step].append(
                            {
                                "patient": pt,
                                "side_err_mm": float(env.tip_to_traj_dist[j].item() * 1000.0),
                                "insert_err_mm": float(env.insert_err[j].item() * 1000.0),
                                "rot_err_deg": float(env.angle[j].item()),
                                "safe_ratio_pct": float((1.0 - unsafe_tol[j].item() / step) * 100.0),
                                "safe_ratio_strict_pct": float((1.0 - unsafe_strict[j].item() / step) * 100.0),
                                "always_safe_pct": 0.0 if ever_unsafe_tol[j].item() else 100.0,
                            }
                        )
        print(
            f"[eval:{method_name}] {args.task}/{args.setting} batch {b + 1}/{n_batches} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    summary = summarize_records(args.task, args.setting, patients, args.num_trials, args.seed, records)
    summary["method"] = method_name
    summary["us_mode"] = us_mode
    summary["us_gain"] = us_gain
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "trials": records}, f, indent=2)
    print(f"RESULT [{method_name} | {args.task} | {args.setting}]: {format_table_row(args.task, summary, primary_steps)}", flush=True)

    if policy is not None and hasattr(policy, "close"):
        policy.close()
    env.close()
    app.close()
    return summary
