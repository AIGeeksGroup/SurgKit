# Foundation models

Models that act (robot policies) or imagine (world models), trained on
real-robot surgical data. All of the ones listed here are NVIDIA's, released
on Hugging Face, and most were trained on [Open-H](dataset.md#open-h-embodiment).

- [What is supported](#what-is-supported)
- [The two interfaces](#the-two-interfaces)
- [GR00T-H](#gr00t-h)
- [Cosmos-H-Surgical-Simulator](#cosmos-h-surgical-simulator)
- [Models without an adapter yet](#models-without-an-adapter-yet)
- [What these models can and cannot tell you in simulation](#what-these-models-can-and-cannot-tell-you-in-simulation)

## What is supported

```bash
surgkit list models                # this table, live, with what is on your disk
surgkit model nvidia/GR00T-H-N1.7  # licence, size, hardware, upstream entry point, caveats
```

| Model | What it does | Size | Commercial use | SurgKit support |
|---|---|---|---|---|
| [`nvidia/GR00T-H-N1.7`](https://huggingface.co/nvidia/GR00T-H-N1.7) | vision-language-action policy (GR00T N1.7) | 6.5 GB | yes | **verified**: adapter `groot-h` run on the released weights ([below](#measured-on-open-h)) |
| [`nvidia/GR00T-H`](https://huggingface.co/nvidia/GR00T-H) | the earlier release (GR00T N1.6) | 6.6 GB | **no** | adapter `groot-h`; not yet run on the released weights |
| [`nvidia/Cosmos-H-Surgical-Simulator`](https://huggingface.co/nvidia/Cosmos-H-Surgical-Simulator) | world model: 1 frame + 12 actions → 12 frames | 4.3 GB | yes | adapter `cosmos-h`; not yet run on the released weights |
| [`nvidia/Cosmos-H-Dreams`](https://huggingface.co/nvidia/Cosmos-H-Dreams) | streaming world model, dVRK suturing | 4.4 GB | yes | catalogued; use upstream code |
| [`nvidia/Cosmos3-H-Dreams`](https://huggingface.co/nvidia/Cosmos3-H-Dreams) | streaming world model, CMR Versius | 77.7 GB | yes | catalogued; use upstream code |
| [`nvidia/Cosmos3-H-Embodied-Nano`](https://huggingface.co/nvidia/Cosmos3-H-Embodied-Nano) | one model: forward dynamics, inverse dynamics, policy | 30.4 GB | yes | catalogued; use upstream code |
| [`nvidia/Cosmos-H-Surgical`](https://huggingface.co/nvidia/Cosmos-H-Surgical) | text/image → surgical video (no actions) | 61.9 GB | yes | catalogued; use upstream code |

Three levels of support, stated per model so that nothing is implied:

- **verified**: the adapter has been run on the released weights (GR00T-H
  N1.7 on this page; see [vision_tools.md](vision_tools.md) for
  those that are);
- **adapter**: an adapter exists, written against the model's source at a
  stated commit and tested against a stand-in that reproduces its interface;
- **catalogued**: SurgKit knows the model (licence, size, hardware, upstream
  entry point), can download it, and has no adapter. Loading it says so and
  points upstream.

The weights are public (not gated) as of 2026-12-20, with one catch found by
trying: GR00T-H N1.7 builds its backbone from `nvidia/Cosmos-Reason2-2B`,
which **is** gated, so its first load needs a Hugging Face account that has
accepted that model's terms and a token (`HF_TOKEN`). Licences differ: read
the model card. "Commercial use: no" means the card releases the model for
non-commercial research only.

## The two interfaces

A policy maps an observation to an action, or to a chunk of future actions:

```python
policy = surgkit.load("nvidia/GR00T-H-N1.7", embodiment_tag="...", cameras={...}, state={...})
policy.bind(env)                 # reads the action layout and camera names
action = policy.act(obs)         # float32 (dim,) or (T, dim)
```

A world model maps frames and actions to future frames, and can stand in for
a simulator:

```python
world = surgkit.load("cosmos-h", repo_dir="~/src/Cosmos-H-Surgical-Simulator", action_encoder=encode)
frames = world.generate(first_frame[None], actions)        # uint8 (T, 288, 512, 3)

env = surgkit.WorldModelEnv(world, initial_frame=first_frame, action=env.spec.action)
```

Both run in closed loop (`surgkit.evaluate`, [evaluation.md](evaluation.md))
and policies also in open loop against recorded data
([dataset.md](dataset.md#open-loop-evaluation)).

## GR00T-H

[github.com/NVIDIA-Medtech/GR00T-H](https://github.com/NVIDIA-Medtech/GR00T-H) · adapter written against `d8369db`.

Two releases share the repository but not the code:

| | `nvidia/GR00T-H-N1.7` | `nvidia/GR00T-H` |
|---|---|---|
| Base | GR00T N1.7, Cosmos-Reason2-2B backbone | GR00T N1.6 (3B) |
| Code | default branch | branch `GR00T-H-N1.6` |
| Licence | NVIDIA Open Model License | NVIDIA non-commercial |
| Training data | 601 h of Open-H: 58 datasets, 7 robot platforms; ultrasound, endoscopy and simulation excluded | Open-H |

Install as upstream describes (`uv sync --python 3.10`), in its own
environment. Because the two releases need different branches, they need
different environments too. Then connect in one of two ways:

```python
# a) GR00T-H's own inference server, which you start in its environment:
#      python gr00t/eval/run_gr00t_server.py --model-path nvidia/GR00T-H-N1.7 --embodiment-tag <TAG>
#    The client side needs only pyzmq and msgpack.
policy = surgkit.load("groot-h", where="local", host="gpu-node", port=5555, cameras={...}, state={...})

# b) a SurgKit worker in the GR00T-H environment (set SURGKIT_GROOT_H_PYTHON):
policy = surgkit.load("nvidia/GR00T-H-N1.7", embodiment_tag="<TAG>", cameras={...}, state={...})
```

What you must supply, because no adapter can guess it:

- **An embodiment the checkpoint knows** (`embodiment_tag`). A checkpoint
  acts only as an embodiment it has statistics for. The released N1.7 has 14
  from Open-H (`cmr_versius`, `hamlyn_dvrk_30hz`, `jhu_imerse_dvrk`,
  `jhu_imerse_dvrk_mono`, `jhu_imerse_star_il`, `jhu_lscr_dvrk_smarts`,
  `obuda_dvrk`, `rob_surgical_bitrack`, `stanford_dvrk_real`,
  `tud_tundra_ur5e`, `turin_mitic_ex_vivo`, `ucb_dvrk`, `ucsd_dvrk`,
  `ustc_torin_tuodao`) and 8 inherited from the base model; `new_embodiment`
  is not among them, and neither is any of the four simulators. Leave the
  tag out and the error lists what your checkpoint has.
- **The mappings** between the model's modality keys and the environment or
  dataset: `cameras` (`{model video key: SurgKit image name}`), `state`
  (`{model state key: SurgKit state name, or [name, start, stop] for a slice,
  {"concat": [...]} to join several, or {"zeros": dim}}`), `action_keys`.
  The model predicts poses relative to the pose in the state and returns them
  as absolute targets, so the state must be the robot's real pose: zeros for
  a pose key give meaningless actions.
- **The action convention.** GR00T-H returns absolute end-effector targets in
  the embodiment's own units and rotation format; simulators mostly take
  relative commands. The conversion depends on both sides and is a function
  you provide (`action_transform`).

See [`examples/06_groot_h_policy.py`](../examples/06_groot_h_policy.py).

The model samples its actions, so two calls on the same observation differ
(by 8 to 9 mm in position in our runs). The adapter re-seeds the sampling at
every `reset()` (`seed=0` by default; `seed=None` to leave it alone), which
makes an evaluation repeat exactly. A model behind `host=` is seeded by its
server, not by SurgKit.

### Measured on Open-H

N1.7 with the embodiment `hamlyn_dvrk_30hz` on
`Surgical/hamlyn/tissue_retraction` (dVRK, 30 Hz, three cameras, 16-D
absolute Cartesian actions), through a SurgKit worker on one NVIDIA L4:
5.6 GB of GPU memory, 7 s to load, 0.16 s per call for a chunk of 50 actions.

```python
policy = surgkit.load(
    "nvidia/GR00T-H-N1.7",
    embodiment_tag="hamlyn_dvrk_30hz",
    cameras={"endoscope": "color", "wrist_left": "wrist_left", "wrist_right": "wrist_right"},
    state={
        "left_arm_pose": ["state.left_arm_cartesian", 0, 7],
        "left_arm_gripper": ["state.left_arm_cartesian", 7, 8],
        "right_arm_pose": ["state.right_arm_cartesian", 0, 7],
        "right_arm_gripper": ["state.right_arm_cartesian", 7, 8],
    },
)
```

Open loop over two episodes, one query every 20 steps, all 50 predicted
steps scored (`surgkit openloop ... --stride 20 --horizon 50 --metrics ...`,
see [dataset.md](dataset.md#open-loop-evaluation)); L is the left arm, R the
right; positions in metres, rotations in degrees:

```text
policy       episodes  errors  MAE [95% CI]                RMSE     cosine  ms/call
-----------  --------  ------  --------------------------  -------  ------  -------
groot-h      2         0       0.04149 [0.04091, 0.04207]  0.09608  0.974   178
hold         2         0       0.02469 [0.02408, 0.0253]   0.09913  0.974   0.00967
mean-action  2         0       0.04998 [0.04777, 0.05219]  0.1108   0.966   0.00481
zero         2         0       0.2889 [0.2832, 0.2946]     0.4096   -       0.0067

policy       L grip   L pos      L rot   R grip  R pos    R rot
-----------  -------  ---------  ------  ------  -------  -----
groot-h      0.152    0.003319   6.497   0.151   0.00949  16.94
hold         0.03348  0.0002588  0.5416  0.1948  0.01109  9.758
mean-action  0.08256  0.0004121  6.143   0.3873  0.01801  14.64
zero         0.5674   0.1439     180     0.3688  0.1805   180
```

Read it with care:

- **These two episodes are training data** (episodes 0 and 1 of a
  sub-dataset whose first 50 episodes are its training split, and which is in
  the model's training recipe). This is a check that the adapter drives the
  model correctly, and a first look, not a result about generalisation. Two
  episodes also make the intervals meaningless.
- **"Stay where you are" is a strong reference.** `hold` beats the model on
  the plain error. The plain error averages metres, quaternion components
  and jaw angles; the breakdown shows why. On the right arm, which does the
  task, the model is closer than `hold` in position (9.5 against 11.1 mm) and
  gripper, and worse in rotation. The left arm does not move in these
  episodes, and the model lets it drift by 3 mm and 6 degrees.
- **How the model was loaded.** GR00T-H N1.7 builds its backbone from
  `nvidia/Cosmos-Reason2-2B`, which is gated; we had no access to it. The run
  above took the backbone's configuration and tokenizer from
  `Qwen/Qwen3-VL-2B-Instruct`, whose files of that kind are identical, and
  every weight from the GR00T-H checkpoint: all 968 tensors of the loaded
  model were compared with the checkpoint and are equal, none comes from
  Qwen. With access to the gated repository no such step is needed.
- Checked along the way: the model expects RGB images (BGR input is worse on
  every metric), its outputs are on the scale of the recorded actions, and
  the adapter's output equals upstream's `get_action` exactly on the same
  observation and seed.

Not yet covered: embodiments whose action chunk does not start at the
observed step are scored on the right steps (the adapter reports
`action_offsets` and the evaluation uses them), but this has been run only
against a stand-in; embodiments whose training target is a future state
rather than the dataset's action feature (SMARTS, TUD, Turin) need a
different reference than the recorded action and are not supported.

The other release, `nvidia/GR00T-H` (N1.6), uses the same adapter with
upstream's `GR00T-H-N1.6` branch and has not been run (non-commercial
weights).

## Cosmos-H-Surgical-Simulator

[github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator) · adapter written against `33ddd5e`.

A Cosmos-Predict2.5 (2B) fine-tune: given one camera frame and twelve future
actions it generates the next twelve frames at 512 × 288. No text prompt.

Install as upstream describes (`uv sync --extra=cu128`, then download the
checkpoint). Besides the 4.3 GB checkpoint the pipeline fetches about 37 GB
of auxiliary Cosmos weights on first use.

```toml
[frameworks.cosmos-h]
python = "~/envs/cosmos-h/bin/python"
cwd = "~/src/Cosmos-H-Surgical-Simulator"      # the pipeline must run from the repository root
```

- **The model does not take raw kinematics.** Each call consumes 12 actions,
  each a 44-dimensional vector in a specific encoding: per arm, position and
  6-D rotation relative to the pose at the start of the window, plus an
  absolute gripper value; z-scored with the statistics of the dataset the
  embodiment was trained on; zero-padded to 44. Raw simulator actions are not
  that. Pass an `action_encoder`; `surgkit.frameworks.cosmos_h` has the
  building blocks (`zscore_encoder`, `prepare_actions`).
- The adapter rolls the model out autoregressively over action sequences of
  any multiple of twelve.
- A world model has no notion of task success. `WorldModelEnv` therefore
  reports no success unless you give it a `judge` function that decides it
  from the generated frames.

Status: tested against a stand-in pipeline; not run on the released weights.

## Models without an adapter yet

SurgKit catalogues these and downloads them; running them means following
their own repositories. What each would need:

| Model | Upstream | Why there is no adapter yet |
|---|---|---|
| Cosmos-H-Dreams | [isaac-for-healthcare/Cosmos-H-Dreams](https://github.com/isaac-for-healthcare/Cosmos-H-Dreams) | a streaming server built on FlashDreams rather than a batch model; needs a client for its stream |
| Cosmos3-H-Dreams | [isaac-for-healthcare/Cosmos3-H-Dreams](https://github.com/isaac-for-healthcare/Cosmos3-H-Dreams) | as above; 78 GB, and the card restricts it to Hopper/Blackwell GPUs |
| Cosmos3-H-Embodied-Nano | [NVIDIA-Medtech/Cosmos3-H-Embodied-Nano](https://github.com/NVIDIA-Medtech/Cosmos3-H-Embodied-Nano) | a plugin for `NVIDIA/cosmos-framework`; the checkpoint must first be converted to the framework's format; it ships an HTTP policy server, and a client for that server is the natural adapter |
| Cosmos-H-Surgical | [NVIDIA-Medtech/Cosmos-H-Surgical](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical) | 62 GB video generator run with `torchrun -m cosmos_h_surgical infer`; no actions, so it fits neither role above |

```bash
surgkit download nvidia/Cosmos-H-Dreams          # works for all of them
```

```python
surgkit.load("nvidia/Cosmos3-H-Dreams")
# SurgKitError: nvidia/Cosmos3-H-Dreams is catalogued but SurgKit has no adapter for it yet.
# Upstream: https://github.com/isaac-for-healthcare/Cosmos3-H-Dreams ...
```

These could not be run on the hardware SurgKit is developed on (a single
24 GB GPU), which is why they stop at the catalogue.

## What these models can and cannot tell you in simulation

GR00T-H and the Cosmos-H models are trained on **real** robots. None was
trained on SurRoL, ORBIT-Surgical, SonoGym or Isaac for Healthcare. That
shapes what an experiment with them means:

- Running a real-data policy zero-shot in a simulator measures the mismatch
  between the two (cameras, kinematics, action convention) at least as much
  as it measures the policy. It is a legitimate sim-to-real-gap measurement,
  and should be labelled as one.
- The like-for-like evaluation of these policies is **open loop on Open-H**,
  per robot and per institution, with the `zero`, `mean-action` and `hold`
  rows next to it ([dataset.md](dataset.md#open-loop-evaluation)).
- The simulators that ship learned checkpoints of their own are listed in
  [simulation.md](simulation.md#policies-that-come-with-the-simulators).
