"""Bring your own policy, then stress it.  Needs nothing but SurgKit.

    python examples/04_custom_policy.py

A policy is a class with `act(obs)`.  The perturbations are wrappers around
the environment; they are defined on the canonical observation and action, so
the same ones apply to every simulator.
"""

import surgkit
from surgkit import wrappers
from surgkit.frameworks.base import Policy


class ProportionalReach(Policy):
    """Moves the tool tip straight at the goal.  Reads only named state entries."""

    def __init__(self, gain=4.0):
        self.gain = gain

    def act(self, obs):
        error = obs["state"]["goal_position"] - obs["state"]["tip_position"]
        action = self.spec.action.zeros()         # self.spec is set by bind(env)
        action[: len(error)] = self.gain * error
        return self.spec.action.clip(action)


CONDITIONS = {
    "clean": lambda env: env,
    "state noise 20 cm": lambda env: wrappers.StateNoise(env, sigma=0.2),
    "action noise 2.0": lambda env: wrappers.ActionNoise(env, sigma=2.0),
    "action delay 6 steps": lambda env: wrappers.ActionDelay(env, steps=6),
}

for label, perturb in CONDITIONS.items():
    with perturb(surgkit.make("toy/Reach-v0")) as env:
        s = surgkit.evaluate(env, ProportionalReach(), episodes=50).summary()
        print("{:22s} success {:5.0%}  [{:.0%}, {:.0%}]   mean steps {:.1f}".format(
            label, s["success_rate"], *s["success_ci"], s["length"]["mean"]))

# The same sweep from a config file, resumable and shardable: see
# configs/benchmarks/smoke.toml and `surgkit bench`.
