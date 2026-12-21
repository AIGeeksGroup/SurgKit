"""Evaluate two policies on a real SurRoL task, on the same episodes, and test the difference.

SurRoL does not need to be installed in the environment you run this from.
Tell SurgKit where it is (see docs/simulation.md#surrol) and run:

    export SURGKIT_SURROL_PYTHON=~/envs/surrol/bin/python
    python examples/02_surrol_evaluate.py
"""

import surgkit
from surgkit.eval import stats

EPISODES = 20

with surgkit.make("surrol/NeedlePick-v0") as env:
    reports = {}
    for name in ("oracle", "random"):
        # The first two episodes are saved as video + trajectory under runs/.
        reports[name] = surgkit.evaluate(
            env,
            surgkit.load(name),
            episodes=EPISODES,           # seeds 0..19 for *both* policies -> a paired design
            record_dir="runs/example-surrol",
            record_episodes=2,
            policy_name=name,
        )
        s = reports[name].summary()
        print("{:7s} success {:.0%}  95% CI [{:.0%}, {:.0%}]  mean steps {:.1f}".format(
            name, s["success_rate"], *s["success_ci"], s["length"]["mean"]))

# Same seeds, so compare episode by episode instead of comparing two averages.
a = [bool(r.success) for r in reports["oracle"].episodes]
b = [bool(r.success) for r in reports["random"].episodes]
test = stats.mcnemar_exact(a, b)
print("oracle succeeded where random failed in {} episodes, the reverse in {}; "
      "exact McNemar p = {:.2g}".format(int(test["a_only"]), int(test["b_only"]), test["p_value"]))
