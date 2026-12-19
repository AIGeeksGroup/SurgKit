#!/usr/bin/env python
"""Closed-loop evaluation for SonoGym privileged ExpertGuidance / ExpertSurgery.

Usage (on AutoDL 4090, after `source /root/autodl-tmp/.autodl/work/env6.sh`):
    python eval_expert.py --task guidance --setting mb_idt --out results/expert_guidance_mb_idt.json
    python eval_expert.py --task guidance --setting mb_odt --out results/expert_guidance_mb_odt.json
    python eval_expert.py --task surgery  --setting mb_idt --out results/expert_surgery_mb_idt.json
"""
import argparse

from sonogym_eval import add_common_eval_args, run_eval


class ExpertPolicy:
    def __init__(self, task: str, env):
        import torch
        from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

        self.task = task
        if task == "guidance":
            from spinal_surgery.lab.controllers.expert_guidance import ExpertGuidance

            self.expert = ExpertGuidance(env.max_action, env.action_scale, [0.02, 0.02, 0.6], env.sim.device)
            self._id_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=env.sim.device)
            self._matrix_from_quat = matrix_from_quat
            self._subtract = subtract_frame_transforms
            self._torch = torch
        else:
            from spinal_surgery.lab.controllers.expert_surgery import ExpertSurgery

            self.expert = ExpertSurgery(env.max_action, env.action_scale, [20.0, 20.0, 20.0, 0.1, 0.1, 0.1], env.sim.device)

    def reset(self):
        pass

    def get_action(self, step, obs, info, env, cam_ctx):
        if self.task == "guidance":
            torch = self._torch
            cmd_diff = info["goal_cmd_pose"] - info["cur_cmd_pose"]
            _, ee_to_h_q = self._subtract(
                info["human_to_ee_pos"],
                info["human_to_ee_quat"],
                torch.zeros_like(info["human_to_ee_pos"]),
                self._id_quat.repeat(env.num_envs, 1),
            )
            rot_m = self._matrix_from_quat(ee_to_h_q)
            diff_pos = torch.stack([cmd_diff[:, 0], torch.zeros_like(cmd_diff[:, 0]), cmd_diff[:, 1]], dim=-1)
            ee_diff = torch.bmm(rot_m, diff_pos.unsqueeze(-1)).squeeze(-1)
            out = torch.stack([ee_diff[:, 0], ee_diff[:, 1], cmd_diff[:, 2]], dim=-1)
            return torch.clamp(out * self.expert.ratio, -self.expert.action_scale, self.expert.action_scale)
        return self.expert.get_action(info)


def main():
    ap = add_common_eval_args(argparse.ArgumentParser())
    args = ap.parse_args()
    run_eval(
        args,
        lambda env, us_mode, us_gain, cam_ctx: ExpertPolicy(args.task, env),
        method_name="expert",
        need_cameras=False,
    )


if __name__ == "__main__":
    main()
