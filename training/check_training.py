#!/usr/bin/env python
"""Self-check for training/ (GPUEpisodeBatcher, SonoGym ACT presets, DDPM vs diffusers, train->save->reload->eval)."""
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
from dataset import GPUEpisodeBatcher, SonoGymLeRobotDataset  # noqa: E402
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

    # 2. SonoGym ACT preset: Task 1 guidance + Task 3 surgery (50x185 5-slice US + 7D task_state) with GPUEpisodeBatcher
    with tempfile.TemporaryDirectory() as tmp:
        # Task 1 guidance preset
        b_gen_g = GPUEpisodeBatcher(
            ROOT / "data_preprocessing/data/lerobot/guidance_mb_p5",
            n_obs_steps=1, horizon=50, device=torch.device("cpu"), cameras=("ultrasound",), max_episodes=1,
        )
        b_g = next(b_gen_g.iter_batches(2))
        assert b_g["image.ultrasound"].dtype == torch.uint8 and b_g["image.ultrasound"].shape == (2, 1, 3, 200, 150)
        act_g = ACTPolicy(
            ACTConfig(
                state_dim=0, action_dim=3, cameras=["ultrasound"], cam_shapes=b_gen_g.meta["cam_shapes"],
                chunk_size=50, n_action_steps=50, pretrained_backbone=False,
            ),
            b_gen_g.meta["stats"],
        )
        loss, logs = act_g(b_g)
        assert isinstance(logs["loss"], torch.Tensor) and torch.isfinite(loss)
        loss.backward()
        p_g = str(pathlib.Path(tmp) / "act_g.pt")
        torch.save(act_g.export_checkpoint({"step": 1}), p_g)
        ev_g = eval_act._load_local_policy("act", p_g, device="cpu")
        ev_g.reset()
        a_g = ev_g.select_action(torch.zeros(2, 16), {"ultrasound": b_g["image.ultrasound"][:, -1].float() / 255.0})
        assert a_g.shape == (2, 3) and torch.isfinite(a_g).all()
        # Verify temporal ensemble works cleanly past chunk_size=50 without index errors
        ev_g.reset()
        u_in = {"ultrasound": b_g["image.ultrasound"][:, -1].float() / 255.0}
        for _ in range(55):
            a_te = ev_g.select_action(None, u_in, temporal_ensemble_coeff=0.01)
            assert a_te.shape == (2, 3) and torch.isfinite(a_te).all()

        # Task 3 surgery preset (50x185 pre-downsampled -> 5x 50x37 batched + 7D task_state [14:21])
        b_gen_s = GPUEpisodeBatcher(
            ROOT / "data_preprocessing/data/lerobot/surgery_mb_p5",
            n_obs_steps=1, horizon=50, device=torch.device("cpu"), cameras=("ultrasound",),
            cam_sizes={"ultrasound": (50, 185)}, max_episodes=1,
        )
        b_s = next(b_gen_s.iter_batches(2))
        assert b_s["image.ultrasound"].shape == (2, 1, 3, 50, 185)
        act_s = ACTPolicy(
            ACTConfig(
                state_dim=7, action_dim=6, cameras=["ultrasound"], cam_shapes=b_gen_s.meta["cam_shapes"],
                chunk_size=50, n_action_steps=50, pretrained_backbone=False, state_slice=(14, 21), split_us_slices=5,
            ),
            b_gen_s.meta["stats"],
        )
        loss, logs = act_s(b_s)
        assert torch.isfinite(loss)
        loss.backward()
        p_s = str(pathlib.Path(tmp) / "act_s.pt")
        torch.save(act_s.export_checkpoint({"step": 1}), p_s)
        ev_s = eval_act._load_local_policy("act", p_s, device="cpu")
        ev_s.reset()
        # Simulate 4090 eval passing 100x370 float ultrasound & full 21D state -> auto resize to 50x185 + slice [14:21]
        a_s = ev_s.select_action(b_s["state"][:, -1], {"ultrasound": torch.rand(2, 3, 100, 370)})
        assert a_s.shape == (2, 6) and torch.isfinite(a_s).all()

        # 3. SonoGym Diffusion Policy presets: Task 1 guidance (US-only, state_dim=0) & Task 3 surgery (5-slice US + 7D state + action_const)
        b_gen_dg = GPUEpisodeBatcher(
            ROOT / "data_preprocessing/data/lerobot/guidance_mb_p5",
            n_obs_steps=2, horizon=16, device=torch.device("cpu"), cameras=("ultrasound",),
            action_start_offset=-1, max_episodes=1,
        )
        b_dg = next(b_gen_dg.iter_batches(2))
        dp_g = DiffusionPolicy(
            DiffusionConfig(
                state_dim=0, action_dim=3, cameras=["ultrasound"], cam_shapes=b_gen_dg.meta["cam_shapes"],
                n_obs_steps=2, horizon=16, n_action_steps=8, down_dims=(64, 128, 256),
                crop_ratio=1.0, num_train_timesteps=10, num_inference_steps=5,
            ),
            b_gen_dg.meta["stats"],
        )
        loss, logs = dp_g(b_dg)
        assert isinstance(logs["loss"], torch.Tensor) and torch.isfinite(loss)
        loss.backward()
        p_dg = str(pathlib.Path(tmp) / "dp_g.pt")
        torch.save(dp_g.export_checkpoint({"step": 1}), p_dg)
        ev_dg = eval_act._load_local_policy("diffusion", p_dg, device="cpu")
        ev_dg.reset()
        a_dg = ev_dg.select_action(torch.zeros(2, 16), {"ultrasound": b_dg["image.ultrasound"][:, -1].float() / 255.0})
        assert a_dg.shape == (2, 3) and torch.isfinite(a_dg).all()

        b_gen_ds = GPUEpisodeBatcher(
            ROOT / "data_preprocessing/data/lerobot/surgery_mb_p5",
            n_obs_steps=2, horizon=16, device=torch.device("cpu"), cameras=("ultrasound",),
            cam_sizes={"ultrasound": (50, 185)}, action_start_offset=-1, max_episodes=1,
        )
        b_ds = next(b_gen_ds.iter_batches(2))
        dp_s = DiffusionPolicy(
            DiffusionConfig(
                state_dim=7, action_dim=6, cameras=["ultrasound"], cam_shapes=b_gen_ds.meta["cam_shapes"],
                n_obs_steps=2, horizon=16, n_action_steps=8, down_dims=(64, 128, 256),
                crop_ratio=1.0, state_slice=(14, 21), split_us_slices=5,
                num_train_timesteps=10, num_inference_steps=5,
            ),
            b_gen_ds.meta["stats"],
        )
        # Verify constant action dim 5 stays ~0 after norm/unnorm (no MIN_MAX blowup)
        assert dp_s.action_const[5].item(), "Expected surgery action dim 5 to be detected as constant"
        loss, logs = dp_s(b_ds)
        assert torch.isfinite(loss)
        loss.backward()
        p_ds = str(pathlib.Path(tmp) / "dp_s.pt")
        torch.save(dp_s.export_checkpoint({"step": 1}), p_ds)
        ev_ds = eval_act._load_local_policy("diffusion", p_ds, device="cpu")
        ev_ds.reset()
        a_ds = ev_ds.select_action(b_ds["state"][:, -1], {"ultrasound": torch.rand(2, 3, 100, 370)})
        assert a_ds.shape == (2, 6) and torch.isfinite(a_ds).all()
        assert a_ds[:, 5].abs().max().item() < 1e-6, f"Constant action dim 5 drifted: {a_ds[:, 5]}"

        # 4. Multimodal Diffusion Policy check (streaming uint8 Dataset)
        ds_m = SonoGymLeRobotDataset(
            ROOT / "data_preprocessing/data/lerobot/guidance_mb_p5",
            n_obs_steps=2, horizon=16, action_start_offset=-1, max_episodes=1,
        )
        b_m = {k: torch.stack([ds_m[0][k], ds_m[5][k]], dim=0) for k in ds_m[0]}
        assert b_m["image.tpv_camera"].dtype == torch.uint8
        dp_m = DiffusionPolicy(
            DiffusionConfig(
                state_dim=16, action_dim=3, cameras=ds_m.meta["cameras"], cam_shapes=ds_m.meta["cam_shapes"],
                n_obs_steps=2, horizon=16, n_action_steps=4, down_dims=(64, 128, 256),
                crop_ratio=0.9, num_train_timesteps=10, num_inference_steps=5,
            ),
            ds_m.meta["stats"],
        )
        loss, logs = dp_m(b_m)
        assert isinstance(logs["loss"], torch.Tensor) and torch.isfinite(loss)
        loss.backward()
        p_d = str(pathlib.Path(tmp) / "dp.pt")
        torch.save(dp_m.export_checkpoint({"step": 1}), p_d)
        ev_d = eval_act._load_local_policy("diffusion", p_d, device="cpu")
        ev_d.reset()
        a_d = ev_d.select_action(b_m["state"][:, -1], {c: b_m[f"image.{c}"][:, -1].float() / 255.0 for c in ds_m.meta["cameras"]})
        assert a_d.shape == (2, 3) and torch.isfinite(a_d).all()

    print("ALL H100-OPTIMIZED TRAINING & EVAL-RELOAD SELF-CHECKS PASSED")


if __name__ == "__main__":
    main()
