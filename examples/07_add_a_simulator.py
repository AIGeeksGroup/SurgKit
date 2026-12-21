"""Add a simulator in one file.  Needs nothing but SurgKit.

    python examples/07_add_a_simulator.py

An adapter is two small classes.  Once registered, the simulator works with
`surgkit.make`, every policy, every wrapper, the benchmark runner and the
remote bridge.  To ship it as a package, declare the entry in your
pyproject.toml instead of calling `register_simulator`:

    [project.entry-points."surgkit.simulators"]
    mysim = "my_package.adapter:ENTRY"
"""

import numpy as np

import surgkit
from surgkit.simulators.base import SimulatorBackend, SurgEnv, TaskInfo


class SutureTensionEnv(SurgEnv):
    """A one-dimensional task: pull a suture to the target tension."""

    def __init__(self, target=0.6, max_episode_steps=30):
        self._target, self._max_steps = float(target), int(max_episode_steps)
        self._tension, self._t = 0.0, 0
        images, state = surgkit.spec_from_obs(self._obs())       # shapes read off one observation
        self.spec = surgkit.EnvSpec(
            id="mysim/SutureTension-v0",
            simulator="mysim",
            task="SutureTension-v0",
            action=surgkit.ActionSpec.box(1, control="delta_tension"),
            images=images,
            state=state,
            robot="needle driver",
            instruction="pull the suture to the target tension",
            max_episode_steps=self._max_steps,
            has_oracle=True,
        )

    def _obs(self):
        image = np.zeros((32, 96, 3), np.uint8)
        image[:, : int(self._tension * 95) + 1, 1] = 200             # a tension bar
        image[:, int(self._target * 95), :] = 255                    # the target mark
        return surgkit.make_obs(
            images={"gauge": image},
            state={"tension": [self._tension], "target": [self._target]},
            instruction="pull the suture to the target tension",
        )

    def reset(self, *, seed=None, options=None):
        rng = np.random.default_rng(seed)
        self._tension, self._t = float(rng.uniform(0.0, 0.2)), 0
        return self._obs(), {}

    def step(self, action):
        action = self.spec.action.validate(action)                   # shape and bounds
        self._tension = float(np.clip(self._tension + 0.1 * action[0], 0.0, 1.0))
        self._t += 1
        error = abs(self._tension - self._target)
        info = {"success": error < 0.02, "metrics": {"tension_error": error}}
        return self._obs(), -error, False, self._t >= self._max_steps, info

    def oracle_action(self):
        return np.clip([(self._target - self._tension) / 0.1], -1.0, 1.0).astype(np.float32)


class MySimBackend(SimulatorBackend):
    name = "mysim"

    def tasks(self):
        return [TaskInfo("SutureTension-v0", "needle driver", "pull a suture to a tension",
                         cameras=True, oracle=True)]

    def make(self, task, **kwargs):
        # A real adapter imports its simulator *here*, not at module level, so
        # that `surgkit list` works without the simulator installed.
        if task != "SutureTension-v0":
            raise surgkit.UnknownIdError("mysim has no task {!r}".format(task))
        return SutureTensionEnv(**kwargs)


ENTRY = surgkit.SimulatorEntry(
    name="mysim",
    title="My simulator",
    summary="A one-file example adapter.",
    entry_point="{}:MySimBackend".format(__name__),
)

if __name__ == "__main__":
    surgkit.register_simulator(ENTRY)
    with surgkit.make("mysim/SutureTension-v0", target=0.7) as env:
        surgkit.check_obs(env.reset(seed=0)[0], env.spec)            # the adapter's contract
        for name in ("oracle", "random", "zero"):
            s = surgkit.evaluate(env, surgkit.load(name), episodes=20).summary()
            print("{:7s} success {:.0%}".format(name, s["success_rate"]))
