#!/usr/bin/env python
"""AutoDL (RTX) simulation rollout for SonoGym -> raw episodes for hai preprocessing.

Runs ONLY the Isaac Sim 6.2 + IsaacLab 3.0 physics & fixed-camera RGB/US rollout.
All LeRobot v2 assembly, H.264 encoding, filtering, and GR00T-H stats run on hai.

Usage (on AutoDL, after `source /root/autodl-tmp/.autodl/work/env6.sh`):
    python rollout_sim.py --task guidance --us conv --patients s0010 --num_episodes 50 \
        --num_envs 8 --out /root/autodl-tmp/raw_rollouts/guidance_mb_p1
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

P5 = ["s0015", "s0028", "s0029", "s0034", "s0038"]
P1 = ["s0010"]
DEFAULT_US_GAIN = {
    ("guidance", "conv"): 1.0,
    ("guidance", "net"): 6.0,
    ("surgery", "conv"): 4.0,
    ("surgery", "net"): 8.0,
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["guidance", "surgery"], required=True)
    ap.add_argument("--us", choices=["conv", "net"], default="conv")
    ap.add_argument("--patients", default="s0010", help="Comma-separated patient IDs, or 'p1'/'p5'")
    ap.add_argument("--us_models", default="", help="Comma-separated pix2pix .pth paths for net mode")
    ap.add_argument("--num_episodes", type=int, default=64)
    ap.add_argument("--target_clean_per_patient", type=int, default=0, help="0 -> off; >0 -> stop once every patient hits N clean eps")
    ap.add_argument("--num_envs", type=int, default=20)
    ap.add_argument("--max_steps", type=int, default=0, help="0 -> 300 (guidance) / 420 (surgery)")
    ap.add_argument("--record_stride", type=int, default=2, help="Env is 60 Hz; stride=2 -> 30 Hz")
    ap.add_argument("--cam_w", type=int, default=640)
    ap.add_argument("--cam_h", type=int, default=480)
    ap.add_argument("--cam_dist", type=float, default=1.35)
    ap.add_argument("--cam_elev", type=float, default=0.58)
    ap.add_argument("--wrist_focal", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--us_gain", type=float, default=0.0, help="0 -> auto per (task, us_mode)")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def _patch_yaml(patients, us_mode, us_models):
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
            # Fix upstream guidance yaml bug: patient_xz_range yaw cap (3.0) < goal (3.14) and init_range (3.5)
            if "robotic_US_guidance" in nm and "patient_xz_range" in d["sim"]:
                d["sim"]["patient_xz_range"][1][2] = max(float(d["sim"]["patient_xz_range"][1][2]), 3.5)
        elif isinstance(d, dict) and "us_generative_cfg" in nm and us_models:
            d["model_path"] = us_models
        return d

    YAML.load = load


def _look_at_xyzw(pos, target, up=(0.0, 0.0, 1.0)):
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


def _extract_us_uint8(task, us_gain, obs):
    """Returns uint8 array: (N, H, W) for guidance, (N, 5, H, W, 3) for surgery."""
    if task == "guidance":
        arr = obs["policy"].detach().cpu().numpy() * us_gain  # (N, 1, H, W)
        return (np.clip(arr[:, 0], 0.0, 1.0) * 255.0).round().astype(np.uint8)
    vol = obs["policy"]["image"].detach().cpu().numpy() * us_gain  # (N, 25|5, H, W)
    vol = (np.clip(vol, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if vol.shape[1] == 25:
        slices = [vol[:, 5 * k : 5 * (k + 1) : 2].transpose(0, 2, 3, 1) for k in range(5)]
    else:
        slices = [np.repeat(vol[:, k : k + 1].transpose(0, 2, 3, 1), 3, axis=-1) for k in range(5)]
    return np.stack(slices, axis=1)  # (N, 5, H, W, 3)


def _extract_seg_uint8(task, us_mode, env):
    """Returns uint8 anatomical segmentation mask aligned with _extract_us_uint8:
    (N, H, W) for guidance, (N, 5, H, W) for surgery.
    Note: label_img_tensor is (N, W, H, e) -> permute(0, 3, 2, 1) gives (N, e, H, W).
    """
    seg = env.US_slicer.label_img_tensor.permute(0, 3, 2, 1).detach().cpu().numpy().astype(np.uint8)
    if task == "guidance":
        return seg[:, 0]
    if us_mode == "net":
        return seg[:, :: env.US_slicer.e_down]
    return seg[:, 2::5]  # center slice of each 3-channel RGB group [5k, 5k+2, 5k+4]


def _is_clean(task, m):
    if task == "guidance":
        return m["pos_err_mm"] <= 5.0
    return m["side_err_mm"] <= 2.0 and m["insert_err_mm"] <= 2.0 and m["safe_ratio"] >= 0.90


def _write_mp4_cv2(path, frames_rgb, fps):
    h, w = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    for f in frames_rgb:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()


def main():
    args = parse_args()
    patients = P1 if args.patients == "p1" else (P5 if args.patients == "p5" else [x.strip() for x in args.patients.split(",")])
    us_models = [x.strip() for x in args.us_models.split(",") if x.strip()]
    max_steps = args.max_steps or (300 if args.task == "guidance" else 420)
    us_gain = args.us_gain if args.us_gain > 0 else DEFAULT_US_GAIN[(args.task, args.us)]
    os.makedirs(args.out, exist_ok=True)
    _patch_yaml(patients, args.us, us_models)

    from isaaclab.app import AppLauncher

    al_ap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(al_ap)
    al_args, _ = al_ap.parse_known_args([])
    al_args.device = "cuda:0"
    al_args.headless = True
    al_args.enable_cameras = True
    app = AppLauncher(al_args).app

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCamera, TiledCameraCfg
    from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat, subtract_frame_transforms
    import spinal_surgery  # noqa: F401
    from spinal_surgery.compat import isaaclab3_compat

    isaaclab3_compat.install()
    if args.task == "guidance":
        from spinal_surgery.tasks.robot_US_guidance import robotic_US_guidance as TM
        from spinal_surgery.lab.controllers.expert_guidance import ExpertGuidance
    else:
        from spinal_surgery.tasks.robot_US_guided_surgery import robotic_US_guided_surgery as TM
        from spinal_surgery.lab.controllers.expert_surgery import ExpertSurgery
    isaaclab3_compat.fix_task_module_quats(TM)

    cls = TM.roboticUSEnv if args.task == "guidance" else TM.roboticUSGuidedSurgeryEnv
    existing = sorted(f for f in os.listdir(args.out) if f.startswith("ep_") and f.endswith(".npz") and not f.endswith(".tmp.npz"))
    ep_id = (max(int(f[3:-4]) for f in existing) + 1) if existing else 0
    clean_per_patient = {pt: 0 for pt in patients}
    if args.target_clean_per_patient > 0 and existing:
        for fname in existing:
            m = json.loads(str(np.load(os.path.join(args.out, fname), allow_pickle=False)["metrics"]))
            pt = m.get("patient")
            if pt in clean_per_patient and _is_clean(args.task, m):
                clean_per_patient[pt] += 1
        if min(clean_per_patient.values()) >= args.target_clean_per_patient:
            print(f"[rollout] already reached target_clean={args.target_clean_per_patient}: {clean_per_patient}", flush=True)
            return
    if ep_id >= args.num_episodes:
        print(f"[rollout] already have {ep_id}/{args.num_episodes} episodes in {args.out}", flush=True)
        return

    cfg = TM.roboticUSEnvCfg() if args.task == "guidance" else TM.roboticUSGuidedSurgeryCfg()
    cfg.num_envs = args.num_envs
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed + ep_id  # Offset RNG on resume to avoid duplicate episodes
    cfg.episode_length_s = float(max_steps + 20) * cfg.sim.dt * cfg.decimation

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

    env_fps = 1.0 / (cfg.sim.dt * cfg.decimation)
    rec_fps = env_fps / args.record_stride
    assert abs(rec_fps - round(rec_fps)) < 1e-3, f"Non-integer rec_fps={rec_fps}"
    rec_fps = int(round(rec_fps))

    if args.task == "guidance":
        expert = ExpertGuidance(env.max_action, env.action_scale, [0.02, 0.02, 0.6], env.sim.device)
        id_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=env.sim.device)  # IsaacLab 3.0 xyzw fix

        def get_expert_action(info):
            cmd_diff = info["goal_cmd_pose"] - info["cur_cmd_pose"]
            _, ee_to_h_q = subtract_frame_transforms(
                info["human_to_ee_pos"], info["human_to_ee_quat"],
                torch.zeros_like(info["human_to_ee_pos"]), id_quat.repeat(env.num_envs, 1),
            )
            rot_m = matrix_from_quat(ee_to_h_q)
            diff_pos = torch.stack([cmd_diff[:, 0], torch.zeros_like(cmd_diff[:, 0]), cmd_diff[:, 1]], dim=-1)
            ee_diff = torch.bmm(rot_m, diff_pos.unsqueeze(-1)).squeeze(-1)
            out = torch.stack([ee_diff[:, 0], ee_diff[:, 1], cmd_diff[:, 2]], dim=-1)
            return torch.clamp(out * expert.ratio, -expert.action_scale, expert.action_scale)
    else:
        expert = ExpertSurgery(env.max_action, env.action_scale, [20.0, 20.0, 20.0, 0.1, 0.1, 0.1], env.sim.device)
        get_expert_action = expert.get_action

    # Aim fixed TPV camera once per env at stationary patient L4 center (zero per-frame jitter)
    obs, info = env.reset()
    zero_act = torch.zeros((env.num_envs, 3 if args.task == "guidance" else 6), device=env.sim.device)
    obs, _, _, _, info = env.step(zero_act)
    # In surgery, human is a non-kinematic RigidObject that slowly slides across episodes; snapshot settled pose to reset each ep
    init_human_state = None
    if args.task == "surgery":
        init_human_state = env.human.data.root_state_w.clone()
        init_human_state[:, 7:] = 0.0
    # In net mode, prime pix2pix histogram on valid skin-contact slices (reset_hist_interval=10M)
    if args.us == "net":
        env.US_slicer.us_sim.step = 0
        env.US_slicer.slice_US(
            env.world_to_human_pos, env.world_to_human_rot, env.US_ee_pose_w[:, :3], env.US_ee_pose_w[:, 3:7]
        )

    if args.task == "guidance":
        env.US_slicer.current_x_z_x_angle_cmd = env.goal_cmd_pose.clone()
        w_ee_p, w_ee_q = env.US_slicer.compute_world_ee_pose_from_cmd(env.world_to_human_pos, env.world_to_human_rot)
        w_ee_r = matrix_from_quat(w_ee_q)
        targets_w = (w_ee_p + w_ee_r[:, :, 2] * env.US_slicer.height).cpu().numpy()

    cam_pos, cam_quat = [], []
    for j in range(env.num_envs):
        if args.task == "guidance":
            target = targets_w[j]
            base_xy = env.robot.data.root_link_state_w[j, :2].cpu().numpy()
            away = target[:2] - base_xy
            away = away / (np.linalg.norm(away) + 1e-9)
            hor = np.array([away[0], away[1], 0.0], dtype=np.float64)
        else:
            rh = matrix_from_quat(env.world_to_human_rot[j : j + 1])[0]
            target = (rh @ env.vertebra_viewer.human_to_traj_pos[j] + env.world_to_human_pos[j]).cpu().numpy()
            # Fixed +X open-side azimuth (FR3 at -Y, KUKA drill at +Y) so all patients share one unobstructed view
            hor = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        pos = target + args.cam_dist * (np.cos(args.cam_elev) * hor + np.sin(args.cam_elev) * np.array([0.0, 0.0, 1.0]))
        cam_pos.append(pos)
        cam_quat.append(_look_at_xyzw(pos, target))

    cam = env.scene["tpv_camera"]
    wrist_cam = env.scene["wrist_camera"]
    cam.set_world_poses(
        positions=torch.tensor(np.stack(cam_pos), dtype=torch.float32, device=env.sim.device),
        orientations=torch.tensor(np.stack(cam_quat), dtype=torch.float32, device=env.sim.device),
        convention="world",
    )

    # Fixed rigid wrist-camera mount in active EE frame (outside tool housing, aimed at tip + skin contact)
    if args.task == "guidance":
        probe_h = float(env.US_slicer.height)
        wrist_local_pos = [0.0, -0.14, -0.04]
        wrist_local_target = [0.0, 0.0, probe_h + 0.02]
        wrist_local_up = [0.0, 0.0, -1.0]
    else:
        # Mounted at wrist flange height (+0.14m above screw_6_65) looking down along drill shaft -> tip (-0.135m)
        wrist_local_pos = [0.0, -0.16, 0.14]
        wrist_local_target = [0.0, 0.0, -0.08]
        wrist_local_up = [0.0, 0.0, 1.0]
    wrist_off_t = torch.tensor(wrist_local_pos, dtype=torch.float32, device=env.sim.device).repeat(env.num_envs, 1)
    wrist_q_t = torch.tensor(
        _look_at_xyzw(wrist_local_pos, wrist_local_target, wrist_local_up), dtype=torch.float32, device=env.sim.device
    ).repeat(env.num_envs, 1)

    meta_path = os.path.join(args.out, "rollout_meta.json")
    all_patients = list(patients)
    if os.path.exists(meta_path):
        prev_patients = json.load(open(meta_path)).get("patients", [])
        all_patients = list(dict.fromkeys(list(prev_patients) + list(patients)))
    with open(meta_path, "w") as f:
        json.dump(
            {
                "task": args.task, "us_mode": args.us, "us_gain": us_gain, "us_models": us_models, "patients": all_patients,
                "fps": rec_fps, "env_fps": env_fps, "record_stride": args.record_stride,
                "max_steps": max_steps, "cam_w": args.cam_w, "cam_h": args.cam_h,
                "cam_dist": args.cam_dist, "cam_elev": args.cam_elev,
                "wrist_cam": {
                    "focal_length": args.wrist_focal,
                    "local_pos": wrist_local_pos,
                    "local_target": wrist_local_target,
                    "local_up": wrist_local_up,
                },
            },
            f, indent=2,
        )

    t_start = time.time()

    while ep_id < args.num_episodes:
        if init_human_state is not None:
            env.human.write_root_state_to_sim(init_human_state)
        obs, info = env.reset()
        obs, _, _, _, info = env.step(zero_act)

        gt_keys = ("gt_seg", "gt_cur_cmd", "gt_goal_cmd", "gt_human_ee") if args.task == "guidance" else (
            "gt_seg", "gt_traj_state", "gt_is_safe", "gt_human_tip"
        )
        buf = {k: [[] for _ in range(env.num_envs)] for k in ("rgb", "wrist", "us", "act", "obs_state", "joint", "eef", *gt_keys)}
        unsafe_steps = torch.zeros(env.num_envs, device=env.sim.device)
        n_steps_counted = 0

        for step in range(max_steps):
            act = get_expert_action(info)
            if step % args.record_stride == 0:
                if args.task == "guidance":
                    ee_w = env.robot.data.body_state_w[:, env.robot_entity_cfg.body_ids[-1], 0:7]
                else:
                    env.get_drill_ee_pose_b()
                    ee_w = env.drill_ee_pose_w
                w_pos, w_quat = combine_frame_transforms(ee_w[:, 0:3], ee_w[:, 3:7], wrist_off_t, wrist_q_t)
                wrist_cam.set_world_poses(positions=w_pos, orientations=w_quat, convention="world")

                env.sim.render()
                cam.update(0.0)
                wrist_cam.update(0.0)
                rgb = cam.data.output["rgb"].detach().cpu().numpy()  # (N, H, W, 3) uint8
                wrist_rgb = wrist_cam.data.output["rgb"].detach().cpu().numpy()  # (N, H, W, 3) uint8
                us = _extract_us_uint8(args.task, us_gain, obs)
                seg_np = _extract_seg_uint8(args.task, args.us, env)
                act_np = act.detach().cpu().numpy().astype(np.float32)

                if args.task == "guidance":
                    wb = env.robot.data.root_link_state_w[:, 0:7]
                    ee_p, ee_q = subtract_frame_transforms(
                        wb[:, 0:3], wb[:, 3:7], ee_w[:, 0:3], ee_w[:, 3:7]
                    )
                    eef_np = torch.cat([ee_p, ee_q], dim=-1).detach().cpu().numpy().astype(np.float32)
                    jp_np = env.robot.data.joint_pos[:, env.robot_entity_cfg.joint_ids].detach().cpu().numpy().astype(np.float32)
                    # Parity with official SonoGym guidance (no privileged cur_cmd_pose in policy state)
                    st_np = np.zeros((env.num_envs, 2), dtype=np.float32)
                    cur_cmd_np = info["cur_cmd_pose"].detach().cpu().numpy().astype(np.float32)
                    goal_cmd_np = info["goal_cmd_pose"].detach().cpu().numpy().astype(np.float32)
                    h_ee_np = torch.cat([info["human_to_ee_pos"], info["human_to_ee_quat"]], dim=-1).detach().cpu().numpy().astype(np.float32)
                else:
                    tip_p, tip_q = combine_frame_transforms(
                        env.drill_ee_pos_b, env.drill_ee_quat_b, env.drill_to_tip_pos, env.drill_to_tip_quat
                    )
                    eef_np = torch.cat([tip_p, tip_q], dim=-1).detach().cpu().numpy().astype(np.float32)
                    jp_np = env.robot_drill.data.joint_pos[:, env.robot_drill_entity_cfg.joint_ids].detach().cpu().numpy().astype(np.float32)
                    st_np = torch.cat([obs["policy"]["pos"], obs["policy"]["quat"]], dim=-1).detach().cpu().numpy().astype(np.float32)
                    traj_st_np = torch.stack(
                        [env.tip_pos_along_traj, env.tip_to_traj_dist, env.traj_to_tip_sin], dim=-1
                    ).detach().cpu().numpy().astype(np.float32)
                    crit_now = env.tip_pos_along_traj > -env.safe_height
                    safe_now = ~(
                        crit_now
                        & ~(
                            (env.tip_to_traj_dist < env.vertebra_viewer.traj_radius + 0.002)
                            & (env.tip_pos_along_traj <= env.vertebra_viewer.traj_half_length + 1e-3)
                        )
                    )
                    safe_np = safe_now.detach().cpu().numpy().astype(np.uint8)
                    h_tip_np = torch.cat([env.human_to_tip_pos, env.human_to_tip_quat], dim=-1).detach().cpu().numpy().astype(np.float32)

                for j in range(env.num_envs):
                    buf["rgb"][j].append(rgb[j])
                    buf["wrist"][j].append(wrist_rgb[j])
                    buf["us"][j].append(us[j])
                    buf["act"][j].append(act_np[j])
                    buf["obs_state"][j].append(st_np[j])
                    buf["joint"][j].append(jp_np[j])
                    buf["eef"][j].append(eef_np[j])
                    buf["gt_seg"][j].append(seg_np[j])
                    if args.task == "guidance":
                        buf["gt_cur_cmd"][j].append(cur_cmd_np[j])
                        buf["gt_goal_cmd"][j].append(goal_cmd_np[j])
                        buf["gt_human_ee"][j].append(h_ee_np[j])
                    else:
                        buf["gt_traj_state"][j].append(traj_st_np[j])
                        buf["gt_is_safe"][j].append(safe_np[j])
                        buf["gt_human_tip"][j].append(h_tip_np[j])

            obs, _, _, _, info = env.step(act)
            n_steps_counted += 1
            if args.task == "surgery":
                crit = env.tip_pos_along_traj > -env.safe_height
                safe_c = crit & (env.tip_to_traj_dist < env.vertebra_viewer.traj_radius + 0.002) & (
                    env.tip_pos_along_traj <= env.vertebra_viewer.traj_half_length + 1e-3
                )
                unsafe_steps += (crit & ~safe_c).float()

        # Compute terminal metrics and save episodes
        for j in range(env.num_envs):
            if ep_id >= args.num_episodes:
                break
            if args.task == "guidance":
                pos_mm = float(torch.norm(env.cur_cmd_pose[j, :2] - env.goal_cmd_pose[j, :2]).item() * env.US_slicer.label_res * 1000.0)
                rot_deg = float(torch.abs(env.cur_cmd_pose[j, 2] - env.goal_cmd_pose[j, 2]).item() * 180.0 / np.pi)
                metrics = {"pos_err_mm": pos_mm, "rot_err_deg": rot_deg, "patient": patients[j % len(patients)]}
            else:
                metrics = {
                    "side_err_mm": float(env.tip_to_traj_dist[j].item() * 1000.0),
                    "insert_err_mm": float(env.insert_err[j].item() * 1000.0),
                    "rot_err_deg": float(env.angle[j].item()),
                    "safe_ratio": float(1.0 - unsafe_steps[j].item() / n_steps_counted),
                    "patient": patients[j % len(patients)],
                }

            stem = os.path.join(args.out, f"ep_{ep_id:06d}")
            _write_mp4_cv2(f"{stem}_tpv.mp4", buf["rgb"][j], rec_fps)
            _write_mp4_cv2(f"{stem}_wrist.mp4", buf["wrist"][j], rec_fps)
            tmp_npz = f"{stem}.tmp.npz"
            gt_payload = {"gt_seg_mask": np.stack(buf["gt_seg"][j], axis=0)}
            if args.task == "guidance":
                gt_payload["gt_cur_cmd_pose"] = np.stack(buf["gt_cur_cmd"][j], axis=0)
                gt_payload["gt_goal_cmd_pose"] = np.stack(buf["gt_goal_cmd"][j], axis=0)
                gt_payload["gt_human_to_ee"] = np.stack(buf["gt_human_ee"][j], axis=0)
            else:
                gt_payload["gt_traj_state"] = np.stack(buf["gt_traj_state"][j], axis=0)
                gt_payload["gt_is_safe"] = np.asarray(buf["gt_is_safe"][j], dtype=np.uint8)
                gt_payload["gt_human_to_tip"] = np.stack(buf["gt_human_tip"][j], axis=0)
                gt_payload["gt_traj_geom"] = np.concatenate(
                    [
                        env.vertebra_viewer.human_to_traj_pos[j].detach().cpu().numpy(),
                        env.vertebra_viewer.traj_drct[j].detach().cpu().numpy(),
                        [
                            float(env.vertebra_viewer.traj_radius[j].item()),
                            float(env.vertebra_viewer.traj_half_length[j].item()),
                        ],
                    ]
                ).astype(np.float32)
            np.savez_compressed(
                tmp_npz,
                us=np.stack(buf["us"][j], axis=0),
                action=np.stack(buf["act"][j], axis=0),
                obs_state=np.stack(buf["obs_state"][j], axis=0),
                joint_pos=np.stack(buf["joint"][j], axis=0),
                eef_pose=np.stack(buf["eef"][j], axis=0),
                metrics=json.dumps(metrics),
                **gt_payload,
            )
            os.replace(tmp_npz, f"{stem}.npz")
            if args.target_clean_per_patient > 0 and _is_clean(args.task, metrics):
                clean_per_patient[metrics["patient"]] += 1
            ep_id += 1

        clean_msg = f" | clean={clean_per_patient}" if args.target_clean_per_patient > 0 else ""
        print(f"[rollout] {ep_id}/{args.num_episodes} eps | elapsed {time.time() - t_start:.1f}s{clean_msg} | last={metrics}", flush=True)
        if args.target_clean_per_patient > 0 and min(clean_per_patient.values()) >= args.target_clean_per_patient:
            print(f"[rollout] reached target_clean={args.target_clean_per_patient}: {clean_per_patient}", flush=True)
            break

    env.close()
    app.close()


if __name__ == "__main__":
    main()
