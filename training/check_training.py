#!/usr/bin/env python
"""Self-check for training/ (real dataset load, SonoGym ACT presets, DDPM vs diffusers, train->save->reload->eval)."""
import pathlib
import py_compile
import sys
import tempfile

from diffusers import DDPMScheduler
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "eval"))

from act import ACTConfig, ACTPolicy  # noqa: E402
from dataset import SonoGymLeRobotDataset  # noqa: E402
from diffusion import DiffusionConfig, DiffusionPolicy, make_cosine_betas  # noqa: E402
import eval_act  # noqa: E402


def main():
    for py in sorted((ROOT / "training").glob("*.py")):
        py_compile.compile(str(py), doraise=True)
    for py in sorted((ROOT / "eval").glob("*.py")):
        py_compile.compile(str(py), doraise=True)

    # 1. Cosine beta schedule exact match with diffusers.DDPMScheduler
    ref = DDPMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2")
    ours = make_cosine_betas(100)
    assert torch.allclose(ours, ref.betas, atol=1e-6), f"Beta mismatch: max diff {(ours - ref.betas).abs().max()}"

    # 2. SonoGym ACT preset: Task 1 guidance (US-only, state_dim=0, preload_ram) + Task 3 surgery (5-slice US + 7D task_state)
    with tempfile.TemporaryDirectory() as tmp:
        # Task 1 guidance preset
        ds_g = SonoGymLeRobotDataset(
            ROOT / "data_preprocessing/data/lerobot/guidance_mb_p5",
            n_obs_steps=1, horizon=50, cameras=("ultrasound",), max_episodes=1, preload_ram=True,
        )
        b_g = {k: torch.stack([ds_g[0][k], ds_g[5][k]], dim=0) for k in ds_g[0]}
        act_g = ACTPolicy(
            ACTConfig(
                state_dim=0, action_dim=3, cameras=["ultrasound"], cam_shapes=ds_g.meta["cam_shapes"],
                chunk_size=50, n_action_steps=50, pretrained_backbone=False,
            ),
            ds_g.meta["stats"],
        )
        loss, logs = act_g.compute_loss(b_g)
        assert torch.isfinite(loss), logs
        loss.backward()
        p_g = str(pathlib.Path(tmp) / "act_g.pt")
        torch.save(act_g.export_checkpoint({"step": 1}), p_g)
        ev_g = eval_act._load_local_policy("act", p_g, device="cpu")
        ev_g.reset()
        a_g = ev_g.select_action(torch.zeros(2, 16), {"ultrasound": b_g["image.ultrasound"][:, -1]})
        assert a_g.shape == (2, 3) and torch.isfinite(a_g).all()

        # Task 3 surgery preset (5-slice US + 7D task_state [14:21])
        ds_s = SonoGymLeRobotDataset(
            ROOT / "data_preprocessing/data/lerobot/surgery_mb_p5",
            n_obs_steps=1, horizon=50, cameras=("ultrasound",), max_episodes=1, preload_ram=True,
        )
        b_s = {k: torch.stack([ds_s[0][k], ds_s[5][k]], dim=0) for k in ds_s[0]}
        act_s = ACTPolicy(
            ACTConfig(
                state_dim=7, action_dim=6, cameras=["ultrasound"], cam_shapes=ds_s.meta["cam_shapes"],
                chunk_size=50, n_action_steps=50, pretrained_backbone=False, state_slice=(14, 21), split_us_slices=5,
            ),
            ds_s.meta["stats"],
        )
        loss, logs = act_s.compute_loss(b_s)
        assert torch.isfinite(loss), logs
        loss.backward()
        p_s = str(pathlib.Path(tmp) / "act_s.pt")
        torch.save(act_s.export_checkpoint({"step": 1}), p_s)
        ev_s = eval_act._load_local_policy("act", p_s, device="cpu")
        ev_s.reset()
        # Pass full 21D state (as eval_act does) and verify automatic [14:21] slicing
        a_s = ev_s.select_action(b_s["state"][:, -1], {"ultrasound": b_s["image.ultrasound"][:, -1]})
        assert a_s.shape == (2, 6) and torch.isfinite(a_s).all()

        # 3. Multimodal Diffusion Policy check
        ds_m = SonoGymLeRobotDataset(
            ROOT / "data_preprocessing/data/lerobot/guidance_mb_p5", n_obs_steps=2, horizon=16, max_episodes=1
        )
        b_m = {k: torch.stack([ds_m[0][k], ds_m[5][k]], dim=0) for k in ds_m[0]}
        dp_m = DiffusionPolicy(
            DiffusionConfig(
                state_dim=16, action_dim=3, cameras=ds_m.meta["cameras"], cam_shapes=ds_m.meta["cam_shapes"],
                n_obs_steps=2, horizon=16, n_action_steps=4, down_dims=(64, 128, 256), num_train_timesteps=10, num_inference_steps=5,
            ),
            ds_m.meta["stats"],
        )
        loss, logs = dp_m.compute_loss(b_m)
        assert torch.isfinite(loss), logs
        loss.backward()
        p_d = str(pathlib.Path(tmp) / "dp.pt")
        torch.save(dp_m.export_checkpoint({"step": 1}), p_d)
        ev_d = eval_act._load_local_policy("diffusion", p_d, device="cpu")
        ev_d.reset()
        a_d = ev_d.select_action(b_m["state"][:, -1], {c: b_m[f"image.{c}"][:, -1] for c in ds_m.meta["cameras"]})
        assert a_d.shape == (2, 3) and torch.isfinite(a_d).all()

    print("ALL SONOGYM ACT & DIFFUSION SELF-CHECKS PASSED")


if __name__ == "__main__":
    main()
