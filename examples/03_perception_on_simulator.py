"""Three incompatible environments, one script.

SurRoL (PyBullet, old gym) renders a frame; a MONAI Model Zoo network
(PyTorch) segments it; this script runs in a third environment that has
neither installed.  SurgKit starts a worker for each and passes arrays between
them.

    export SURGKIT_SURROL_PYTHON=~/envs/surrol/bin/python
    export SURGKIT_MONAI_PYTHON=~/envs/monai/bin/python
    python examples/03_perception_on_simulator.py

Note on what this shows.  `endoscopic_tool_segmentation` was trained on real
endoscopy video, and SurRoL's renderings are far from that distribution.  On
the frame below it marks the instrument's metallic wrist and misses the black
shaft.  How well real-data models transfer to simulator images is something to
measure, not assume; this file only shows the plumbing that makes measuring it
a few lines.
"""

import numpy as np

import surgkit

env = surgkit.make("surrol/NeedlePick-v0")
segmenter = surgkit.load("monai", bundle="endoscopic_tool_segmentation")

# Direct use: any image from any simulator.
obs, _ = env.reset(seed=0)
frame = obs["images"]["scene"]
out = segmenter.predict(frame)
print("frame", frame.shape, "-> mask", out["mask"].shape,
      "| pixels labelled 'tool': {:.1%}".format(float(out["mask"].mean())))

# As a wrapper: the model's outputs become part of every observation, so a
# policy can consume them like any other camera or state entry.
wrapped = surgkit.wrappers.PerceptionOverlay(env, segmenter, camera="scene")
obs, _ = wrapped.reset(seed=0)
print("observation now has images:", sorted(obs["images"]), "and state:", sorted(obs["state"]))

try:
    from PIL import Image

    side_by_side = np.concatenate([obs["images"]["scene"], obs["images"]["scene.mask"]], axis=1)
    Image.fromarray(side_by_side).save("runs/example-perception.png")
    print("wrote runs/example-perception.png")
except ImportError:
    pass

segmenter.close()
env.close()
