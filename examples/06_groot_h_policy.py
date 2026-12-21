"""Template: evaluate a GR00T-H checkpoint in a simulator.

NOT RUN BY THE SURGKIT TEST SUITE AGAINST REAL WEIGHTS.  The adapter is tested
against a stand-in that speaks GR00T-H's wire protocol; running this file
needs a GR00T-H installation and a checkpoint, both of which are gated behind
NVIDIA's licences (docs/foundation_models.md#gr00t-h).

One fact decides what you can expect: at the time of writing there is no
public GR00T-H checkpoint trained on any of the simulators SurgKit supports.
The base model does not know a simulator's cameras, state layout or action
convention.  You need a checkpoint fine-tuned on demonstrations from the
simulator you evaluate in (the MAPS branch of this repository does this for
SonoGym), and the mappings below must match what it was fine-tuned with.

Two ways to run the model:

  a) start GR00T-H's own server in its environment
         python gr00t/eval/run_gr00t_server.py --model-path <ckpt> \
             --embodiment-tag new_embodiment --port 5555
     and connect with host=/port= (as below);
  b) let SurgKit start a worker: set SURGKIT_GROOT_H_PYTHON and drop host/port.
"""

import surgkit

ENV_ID = "sonogym/Isaac-robot-US-guidance-v0"

policy = surgkit.load(
    "groot-h",
    where="local",                    # the adapter itself is light; the model is behind ZMQ
    host="127.0.0.1",
    port=5555,
    embodiment_tag="new_embodiment",
    # model camera key  <-  SurgKit camera name
    cameras={"ultrasound": "ultrasound"},
    # model state key   <-  SurgKit state name (or [name, start, stop] for part of a vector)
    state={"probe_pose": "policy"},
    # concatenated, in this order, into the environment's action vector
    action_keys=["probe_delta"],
    instruction="move the ultrasound probe to the standard view of the L4 vertebra",
)

with surgkit.make(ENV_ID) as env:
    report = surgkit.evaluate(
        env,
        policy,
        episodes=50,
        n_action_steps=8,             # execute 8 of the 16 predicted actions, then replan
        record_dir="runs/groot-h-sonogym",
        record_episodes=3,
    )
print(report.summary())
policy.close()
