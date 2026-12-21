"""Roll a policy out inside a world model instead of a physics simulator.

    python examples/05_world_model_env.py

`WorldModelEnv` gives a video world model the same interface as a simulator.
This file uses a tiny stand-in model so that it runs anywhere; with
Cosmos-H-Surgical-Simulator installed (docs/foundation_models.md#cosmos-h-surgical-simulator)
replace `Drift()` by

    model = surgkit.load("cosmos-h", repo_dir="~/src/Cosmos-H-Surgical-Simulator",
                         action_encoder=...)   # see surgkit.frameworks.cosmos_h

and pass a real first frame.  Nothing else changes.
"""

import numpy as np

import surgkit
from surgkit.frameworks.base import WorldModel
from surgkit.frameworks.baselines import FunctionPolicy


class Drift(WorldModel):
    """Stand-in: shifts the image by the commanded (dx, dy), one frame per action."""

    frames_per_action = 1.0
    actions_per_call = 12          # Cosmos-H also consumes 12 actions per call

    def generate(self, frames, actions, *, prompt=None, seed=None):
        frame, out = frames[-1], []
        for dx, dy in np.round(actions[:, :2] * 4).astype(int):
            frame = np.roll(frame, shift=(dy, dx), axis=(0, 1))
            out.append(frame)
        return np.stack(out)


first_frame = np.zeros((72, 128, 3), np.uint8)
first_frame[30:42, 20:32] = (220, 60, 60)          # a red "instrument"


def reached_right_half(frames):
    """A judge turns generated frames into success.  Here: is the red patch on the right?"""
    red = frames[-1][..., 0] > 128
    return bool(red.any() and np.nonzero(red)[1].mean() > 64)


env = surgkit.WorldModelEnv(
    Drift(),
    initial_frame=first_frame,
    action=surgkit.ActionSpec.box(2, control="delta_position"),
    max_episode_steps=24,
    judge=reached_right_half,
)

move_right = FunctionPolicy(
    lambda obs: np.tile(np.array([1.0, 0.0], np.float32), (12, 1))   # a chunk of 12 actions
)
for name, policy in (("move-right", move_right), ("zero", surgkit.load("zero"))):
    s = surgkit.evaluate(env, policy, episodes=5).summary()
    print("{:11s} success in imagination: {:.0%}".format(name, s["success_rate"]))
env.close()
