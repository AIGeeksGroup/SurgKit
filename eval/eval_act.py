#!/usr/bin/env python
"""Closed-loop SonoGym evaluation for ACT baseline checkpoints.

Directly loads self-contained `.pt` checkpoints produced by `training/train_act.py`
inside AutoDL 4090's `sg6` environment (pure torch + torchvision; no extra server needed).

Usage (on AutoDL 4090, after `source /root/autodl-tmp/.autodl/work/env6.sh`):
    python eval_act.py --task guidance --setting mb_idt \
        --ckpt /root/autodl-tmp/ckpts/act_guidance_mb_p5_250k.pt \
        --out results/act_guidance_mb_idt_te.json
"""
import argparse
from pathlib import Path
import sys

import numpy as np

from sonogym_eval import (
    ZmqPolicyClient,
    add_common_eval_args,
    eef_pose_to_sonogym_action,
    extract_multimodal_obs,
    extract_us_rgb_uint8,
    run_eval,
)

TRAINING_DIR = Path(__file__).resolve().parent.parent / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))


def _load_local_policy(policy_type: str, ckpt_path: str, device: str):
    if policy_type == "act":
        from act import ACTPolicy

        return ACTPolicy.from_checkpoint(ckpt_path, device=device)
    from diffusion import DiffusionPolicy

    return DiffusionPolicy.from_checkpoint(ckpt_path, device=device)


def _extract_state_and_images(task: str, us_gain: float, env, obs, cam_ctx, cameras: list[str]):
    import torch

    device = env.sim.device
    need_rgb = any(c != "ultrasound" for c in cameras)
    if need_rgb:
        mm = extract_multimodal_obs(task, env, obs, cam_ctx, us_gain)
        images = {
            cam: torch.from_numpy(mm["video"][cam][:, 0]).permute(0, 3, 1, 2).float().div_(255.0).to(device)
            for cam in cameras
        }
        parts = [mm["state"]["joint_angles"][:, 0], mm["state"]["eef_pose"][:, 0]]
        if "task_state" in mm["state"]:
            parts.append(mm["state"]["task_state"][:, 0])
        else:
            parts.append(np.zeros((mm["state"]["joint_angles"].shape[0], 2), dtype=np.float32))
        state = torch.from_numpy(np.concatenate(parts, axis=-1)).to(device)
        return state, images, mm

    # US-only fast path (headless, no RGB TiledCamera rendering)
    us = extract_us_rgb_uint8(task, us_gain, obs)
    images = {"ultrasound": torch.from_numpy(us).permute(0, 3, 1, 2).float().div_(255.0).to(device)}
    if task == "guidance":
        state = torch.zeros((env.num_envs, 16), dtype=torch.float32, device=device)
    else:
        from isaaclab.utils.math import combine_frame_transforms

        env.get_drill_ee_pose_b()
        tip_p, tip_q = combine_frame_transforms(
            env.drill_ee_pos_b, env.drill_ee_quat_b, env.drill_to_tip_pos, env.drill_to_tip_quat
        )
        jp = env.robot_drill.data.joint_pos[:, env.robot_drill_entity_cfg.joint_ids].float()
        ts = torch.cat([obs["policy"]["pos"], obs["policy"]["quat"]], dim=-1).float()
        state = torch.cat([jp, tip_p.float(), tip_q.float(), ts], dim=-1)
    return state, images, None


class BaselineClosedLoopPolicy:
    def __init__(
        self,
        policy_type: str,
        task: str,
        us_gain: float,
        action_space: str,
        control_stride: int,
        exec_horizon: int | None,
        ckpt: str | None,
        host: str | None,
        port: int,
        timeout_ms: int,
        num_inference_steps: int | None,
        temporal_ensemble_coeff: float | None,
        device: str,
    ):
        assert bool(ckpt) ^ bool(host), "Specify exactly one of --ckpt or --host"
        self.task = task
        self.us_gain = us_gain
        self.action_space = action_space
        self.control_stride = control_stride
        self.exec_horizon = exec_horizon
        self.temporal_ensemble_coeff = temporal_ensemble_coeff
        self._cur_action = None

        if ckpt:
            self.policy = _load_local_policy(policy_type, ckpt, device=device)
            if num_inference_steps is not None and hasattr(self.policy.cfg, "num_inference_steps"):
                self.policy.cfg.num_inference_steps = num_inference_steps
            if hasattr(self.policy.cfg, "temporal_ensemble_coeff"):
                self.policy.cfg.temporal_ensemble_coeff = temporal_ensemble_coeff
            self.cameras = list(self.policy.cfg.cameras)
            self.client = None
        else:
            self.policy = None
            self.cameras = ["tpv_camera", "wrist_camera", "ultrasound"]
            self.client = ZmqPolicyClient(host=host, port=port, timeout_ms=timeout_ms)
            self.client.ping()

    def reset(self):
        self._cur_action = None
        if self.policy is not None:
            self.policy.reset()
        else:
            self.client.reset()

    def get_action(self, step, obs, info, env, cam_ctx):
        import torch

        if step % self.control_stride == 0 or self._cur_action is None:
            state, images, mm = _extract_state_and_images(self.task, self.us_gain, env, obs, cam_ctx, self.cameras)
            if self.policy is not None:
                self._cur_action = self.policy.select_action(state, images, n_action_steps=self.exec_horizon)
            else:
                act_dict, _ = self.client.get_action(mm)
                self._cur_action = torch.as_tensor(act_dict["action"], dtype=torch.float32, device=env.sim.device)

        if self.action_space == "eef_pose":
            return eef_pose_to_sonogym_action(self.task, env, self._cur_action)
        return self._cur_action

    def close(self):
        if self.client is not None:
            self.client.close()


def run_baseline_cli(policy_type: str):
    ap = add_common_eval_args(argparse.ArgumentParser())
    ap.add_argument("--ckpt", default=None, help="Path to self-contained .pt checkpoint from training/")
    ap.add_argument("--host", default=None, help="Optional ZMQ policy server host")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--timeout_ms", type=int, default=60000)
    ap.add_argument("--action_space", choices=["delta", "eef_pose"], default="delta")
    ap.add_argument("--control_stride", type=int, default=2, help="60 Hz env steps per 30 Hz policy step")
    default_exec_horizon = 4 if policy_type == "diffusion" else None
    default_te = 0.01 if policy_type == "act" else None
    ap.add_argument(
        "--exec_horizon",
        type=int,
        default=default_exec_horizon,
        help="Override n_action_steps per chunk (default: 4 for diffusion, ckpt value for ACT)",
    )
    ap.add_argument(
        "--temporal_ensemble_coeff",
        type=float,
        default=default_te,
        help="ACT only: exponential temporal ensembling k (default: 0.01; pass <0 to disable)",
    )
    ap.add_argument("--num_inference_steps", type=int, default=None, help="Diffusion only: override DDPM/DDIM steps")
    args = ap.parse_args()
    if args.temporal_ensemble_coeff is not None and args.temporal_ensemble_coeff < 0:
        args.temporal_ensemble_coeff = None
    need_cameras = True
    if args.ckpt:
        import torch

        ckpt_cams = torch.load(args.ckpt, map_location="cpu", weights_only=False)["config"]["cameras"]
        need_cameras = any(c != "ultrasound" for c in ckpt_cams)
    run_eval(
        args,
        lambda env, us_mode, us_gain, cam_ctx: BaselineClosedLoopPolicy(
            policy_type=policy_type,
            task=args.task,
            us_gain=us_gain,
            action_space=args.action_space,
            control_stride=args.control_stride,
            exec_horizon=args.exec_horizon,
            ckpt=args.ckpt,
            host=args.host,
            port=args.port,
            timeout_ms=args.timeout_ms,
            num_inference_steps=args.num_inference_steps,
            temporal_ensemble_coeff=args.temporal_ensemble_coeff,
            device=str(env.sim.device),
        ),
        method_name=policy_type,
        need_cameras=need_cameras,
    )


if __name__ == "__main__":
    run_baseline_cli("act")
