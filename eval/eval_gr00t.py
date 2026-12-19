#!/usr/bin/env python
"""Closed-loop SonoGym evaluation for GR00T-H checkpoints via ZMQ PolicyServer.

Server (in `MAPS` env on 4090, or on `hai` with SSH tunnel `-L 5555:127.0.0.1:5555`):
    python src/GR00T-H/gr00t/eval/run_gr00t_server.py \
        --model-path <ckpt_dir> --embodiment-tag new_embodiment --port 5555

Client (on AutoDL 4090, after `source /root/autodl-tmp/.autodl/work/env6.sh`):
    python eval_gr00t.py --task guidance --setting mb_idt --port 5555 \
        --out results/gr00t_guidance_mb_idt.json
"""
import argparse

from sonogym_eval import (
    ZmqPolicyClient,
    add_common_eval_args,
    eef_pose_to_sonogym_action,
    extract_multimodal_obs,
    run_eval,
)


class Gr00tClosedLoopPolicy:
    """Queries a GR00T-H/MAPS ZMQ PolicyServer for 30 Hz Copy-EEF chunks and tracks them at 60 Hz."""

    def __init__(
        self,
        task: str,
        us_gain: float,
        host: str,
        port: int,
        exec_horizon: int,
        control_stride: int,
        action_key: str,
        timeout_ms: int,
    ):
        self.task = task
        self.us_gain = us_gain
        self.exec_horizon = exec_horizon
        self.control_stride = control_stride
        self.action_key = action_key
        self.client = ZmqPolicyClient(host=host, port=port, timeout_ms=timeout_ms)
        self.client.ping()
        self._chunk = None
        self._chunk_idx = 0

    def reset(self):
        self.client.reset()
        self._chunk = None
        self._chunk_idx = 0

    def get_action(self, step, obs, info, env, cam_ctx):
        if step % self.control_stride == 0:
            if self._chunk is None or self._chunk_idx >= self.exec_horizon:
                mm_obs = extract_multimodal_obs(self.task, env, obs, cam_ctx, self.us_gain)
                act_dict, _ = self.client.get_action(mm_obs)
                self._chunk = act_dict[self.action_key]  # (N, H, 7) absolute base-frame eef_pose
                assert self._chunk.ndim == 3 and self._chunk.shape[-1] == 7, f"Unexpected {self.action_key} shape {self._chunk.shape}"
                assert self.exec_horizon <= self._chunk.shape[1], (
                    f"exec_horizon={self.exec_horizon} exceeds model horizon={self._chunk.shape[1]}"
                )
                self._chunk_idx = 0
            self._cur_target = self._chunk[:, self._chunk_idx, :]
            self._chunk_idx += 1
        return eef_pose_to_sonogym_action(self.task, env, self._cur_target)

    def close(self):
        self.client.close()


def add_gr00t_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    add_common_eval_args(ap)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--exec_horizon", type=int, default=8, help="Number of 30 Hz steps executed per chunk (<=16)")
    ap.add_argument("--control_stride", type=int, default=2, help="60 Hz env steps per 30 Hz policy step")
    ap.add_argument("--action_key", default="eef_pose")
    ap.add_argument("--timeout_ms", type=int, default=60000)
    return ap


def run_gr00t_cli(method_name: str = "gr00t_h"):
    ap = add_gr00t_args(argparse.ArgumentParser())
    args = ap.parse_args()
    run_eval(
        args,
        lambda env, us_mode, us_gain, cam_ctx: Gr00tClosedLoopPolicy(
            task=args.task,
            us_gain=us_gain,
            host=args.host,
            port=args.port,
            exec_horizon=args.exec_horizon,
            control_stride=args.control_stride,
            action_key=args.action_key,
            timeout_ms=args.timeout_ms,
        ),
        method_name=method_name,
        need_cameras=True,
    )


if __name__ == "__main__":
    run_gr00t_cli("gr00t_h")
