"""The whole interface in one file.  Needs nothing but SurgKit.

    python examples/01_quickstart.py

Swap "toy/PickLift-v0" for "surrol/NeedlePick-v0" (or any id printed by
`surgkit list tasks`) and nothing else in this file changes.
"""

import surgkit

ENV_ID = "toy/PickLift-v0"

env = surgkit.make(ENV_ID)
print(env.spec.id, "| robot:", env.spec.robot, "| action:", env.spec.action.dim, "numbers")
print("  cameras:", {name: spec.shape for name, spec in env.spec.images.items()})
print("  state:  ", {name: spec.shape for name, spec in env.spec.state.items()})

# One episode by hand.  Observations look the same in every simulator:
#   obs["images"][camera] -> uint8 (H, W, 3)
#   obs["state"][name]    -> float32 1-D
#   obs["instruction"]    -> str
obs, info = env.reset(seed=0)
print("  instruction:", repr(obs["instruction"]))
done = False
while not done:
    action = env.oracle_action()  # the simulator's scripted expert, where it has one
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print("  episode finished, success =", info.get("success"))

# Many episodes, with statistics.  Policies are loaded by name like environments.
for name in ("oracle", "random"):
    report = surgkit.evaluate(env, surgkit.load(name), episodes=20)
    s = report.summary()
    low, high = s["success_ci"]
    print("  {:7s} success {:.0%}  (95% CI {:.0%}-{:.0%}, n={})".format(
        name, s["success_rate"], low, high, s["episodes"]))

env.close()
