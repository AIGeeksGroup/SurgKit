#!/usr/bin/env python
"""Offline self-check for eval/ scripts (math, US formatting, ZMQ wire compat, metrics)."""
import pathlib
import py_compile
import sys

import msgpack
import numpy as np
import torch

EVAL_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
import sonogym_eval as se  # noqa: E402
from gr00t.policy.server_client import MsgSerializer  # noqa: E402


def main():
    for py in sorted(EVAL_DIR.glob("*.py")):
        py_compile.compile(str(py), doraise=True)

    # 1. quat_xyzw_to_rotvec round-trip (both w >= 0 and w < 0 hemispheres)
    rng = np.random.default_rng(0)
    axes = rng.normal(size=(64, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = rng.uniform(0.0, np.pi - 1e-3, size=(64, 1))
    rv_gt = torch.tensor(axes * angles, dtype=torch.float32)
    half = torch.tensor(0.5 * angles, dtype=torch.float32)
    q = torch.cat([torch.tensor(axes, dtype=torch.float32) * torch.sin(half), torch.cos(half)], dim=-1)
    q_neg = -q
    assert torch.allclose(se.quat_xyzw_to_rotvec(q), rv_gt, atol=1e-4)
    assert torch.allclose(se.quat_xyzw_to_rotvec(q_neg), rv_gt, atol=1e-4)
    assert torch.allclose(se.quat_xyzw_to_rotvec(torch.tensor([[0.0, 0.0, 0.0, 1.0]])), torch.zeros(1, 3), atol=1e-6)

    # 2. ZmqPolicyClient <-> GR00T MsgSerializer wire compatibility
    sample = {
        "endpoint": "get_action",
        "data": {
            "observation": {
                "video": {"tpv_camera": np.zeros((2, 1, 8, 8, 3), dtype=np.uint8)},
                "state": {"eef_pose": np.ones((2, 1, 7), dtype=np.float32)},
                "language": {"task": [[se.TASK_TEXT["guidance"]], [se.TASK_TEXT["guidance"]]]},
            }
        },
    }
    raw = msgpack.packb(sample, default=se.ZmqPolicyClient._encode)
    decoded_by_server = MsgSerializer.from_bytes(raw)
    assert np.array_equal(decoded_by_server["data"]["observation"]["video"]["tpv_camera"], sample["data"]["observation"]["video"]["tpv_camera"])
    server_resp = MsgSerializer.to_bytes(({"eef_pose": np.full((2, 16, 7), 0.5, dtype=np.float32)}, {}))
    decoded_by_client = msgpack.unpackb(server_resp, object_hook=se.ZmqPolicyClient._decode)
    assert decoded_by_client[0]["eef_pose"].shape == (2, 16, 7)

    # 3. US RGB extraction shapes match build_lerobot_v2.py
    g_obs = {"policy": torch.rand(4, 1, 200, 150)}
    assert se.extract_us_rgb_uint8("guidance", 1.0, g_obs).shape == (4, 200, 150, 3)
    s_conv = {"policy": {"image": torch.rand(4, 25, 50, 37)}}
    s_net = {"policy": {"image": torch.rand(4, 5, 50, 37)}}
    assert se.extract_us_rgb_uint8("surgery", 4.0, s_conv).shape == (4, 100, 370, 3)
    assert se.extract_us_rgb_uint8("surgery", 8.0, s_net).shape == (4, 100, 370, 3)

    # 4. Summary & table row formatting
    g_rec = {300: [{"patient": "s0015", "pos_err_mm": 0.03, "rot_err_deg": 0.01}] * 10}
    g_sum = se.summarize_records("guidance", "mb_idt", se.P5, 10, 10000, g_rec)
    assert "0.03 ± 0.00 mm" in se.format_table_row("guidance", g_sum, 300)
    s_rec = {420: [{"patient": "s0015", "side_err_mm": 0.07, "insert_err_mm": 0.20, "rot_err_deg": 0.74, "safe_ratio_pct": 100.0}] * 10}
    s_sum = se.summarize_records("surgery", "mb_idt", se.P5, 10, 10000, s_rec)
    assert "100.0 ± 0.0 %" in se.format_table_row("surgery", s_sum, 420)

    print("ALL EVAL SELF-CHECKS PASSED")


if __name__ == "__main__":
    main()
