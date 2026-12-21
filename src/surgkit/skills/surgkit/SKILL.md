---
name: surgkit
description: Run surgical-robotics experiments with the SurgKit toolkit - list and run simulator tasks, evaluate robot policies, browse and load the Open-H dataset, compare policies with recorded actions, segment or ask questions about CT volumes with medical vision models. Use when a task mentions SurgKit, a surgical simulator (SurRoL, ORBIT-Surgical, SonoGym, Isaac for Healthcare), GR00T-H, Cosmos-H, MONAI, NV-Segment, NV-Reason, Open-H, or evaluating a surgical robot policy.
license: see the SurgKit repository
---

# SurgKit

SurgKit is a Python package and a command, `surgkit`, giving one interface to
surgical-robot simulators, foundation models, medical vision models and
datasets. Use the command for anything it covers; write Python only when the
command cannot express the task.

## Rules

1. **Find out what is usable before you plan.** Run `surgkit doctor`. A
   backend marked `--` is not installed here; do not try to install simulators
   or download multi-gigabyte weights unless the user asked for it. Say what
   is missing instead.
2. **Never invent results.** Report the numbers the commands print, with the
   number of episodes behind them. If a command fails, show the error.
3. **A success rate needs its sample size.** Quote the confidence interval the
   command prints. Fewer than about 20 episodes is a smoke test, not a result.
4. **Licences belong to the user.** Some models are released for
   non-commercial use only (`surgkit list models`, column `commercial`). Do
   not download a model or accept a licence on the user's behalf without being
   asked.
5. Model output about a medical image is a model's output, not a diagnosis.
   Say so when you relay it.

## Find your way

```sh
surgkit doctor                      # which backends are usable here, and how to enable the rest
surgkit list simulators             # simulators and their status
surgkit list tasks                  # every task id, e.g. surrol/NeedlePick-v0
surgkit list frameworks             # policies, world models, vision models, agents
surgkit list models                 # released checkpoints: licence, size, level of support
surgkit model nvidia/NV-Segment-CT  # everything known about one model
surgkit info surrol/NeedlePick-v0   # observation and action layout of a task (JSON)
```

Every command accepts `--help`.

## Evaluate a policy in simulation

```sh
surgkit run surrol/NeedlePick-v0 --policy oracle --episodes 50 --json
```

`--policy` is a framework name: `oracle` (the simulator's scripted expert),
`random`, `zero`, or a learned policy such as `groot-h`. Arguments for the
policy go in `--policy-kwargs '{"key": value}'`, for the environment in
`--env-kwargs`. Episode `i` uses seed `--seed + i`, so two policies run with
the same options see the same episodes and can be compared pairwise.

For a grid of tasks, policies and perturbations, write a TOML file (see
`configs/benchmarks/` in the repository) and run:

```sh
surgkit bench my_benchmark.toml          # resumable: rerun after an interruption
surgkit summary runs/my_benchmark        # the table again
surgkit summary runs/my_benchmark --compare policy_a policy_b   # paired test
```

## Datasets and open-loop evaluation

```sh
surgkit collect toy/PickLift-v0 --policy oracle --episodes 20 --out data/picklift
surgkit openloop data/picklift --policy zero --policy mean-action --policy <name>
```

Open-loop evaluation feeds recorded observations to a policy and compares its
actions with the recorded ones (mean absolute error, with a confidence
interval over episodes). It needs no simulator. Always include `mean-action`:
a policy that does not beat it has learned nothing about the observations.
Open-loop error is not task success; do not present it as such.

Open-H is a 4.5 TB collection of 165 sub-datasets. Never download all of it.

```sh
surgkit open-h list suturing                      # search the catalogue (no download)
surgkit open-h list --category Ultrasound
surgkit open-h info Surgical/hamlyn/tissue_lifting
surgkit open-h download Surgical/hamlyn/tissue_lifting --dest data/open-h --episodes 2
surgkit openloop Surgical/hamlyn/tissue_lifting --open-h data/open-h --policy zero --policy mean-action --policy hold
```

## Medical vision models

```sh
surgkit predict nvidia/NV-Segment-CT scan.nii.gz --kwargs '{"labels": ["spleen", "liver"]}' --out seg.npz
surgkit ask nvidia/NV-Reason-CT scan.nii.gz "Write a structured abdominal CT report." --kwargs '{"region": "abdomen"}'
surgkit predict monai scan.nii.gz --load-kwargs '{"bundle": "spleen_ct_segmentation"}' --out seg.npz
```

`predict` prints the shape of each returned array and, for masks, how many
voxels each label has. `--out` saves the arrays as `.npz` (`numpy.load`).

## Python, when the command is not enough

```python
import surgkit

env = surgkit.make("surrol/NeedlePick-v0")
policy = surgkit.load("oracle")
report = surgkit.evaluate(env, policy, episodes=20)
print(report.summary())          # success_rate, success_ci, return, length, metrics
env.close(); policy.close()
```

An observation is `{"images": {name: uint8 (H, W, 3)}, "state": {name: float32 1-D}, "instruction": str}`;
an action is a `float32` vector whose layout `env.spec.action` describes.
`surgkit.make` and `surgkit.load` start a backend in its own environment when
it is configured that way, so the same code runs wherever the backend lives.

## Reporting

End with: what you ran (the exact commands), the numbers with their sample
sizes and intervals, what could not be run and why, and what the numbers do
not show.
