# Simulation

SurgKit puts four surgical-robot simulators behind one environment interface.
This page shows how to use them, then how to install each one and what to
know about it.

- [The interface](#the-interface)
- [What is supported](#what-is-supported)
- [SurRoL](#surrol)
- [ORBIT-Surgical](#orbit-surgical)
- [SonoGym](#sonogym)
- [Isaac for Healthcare](#isaac-for-healthcare)
- [Stress tests that work in every simulator](#stress-tests-that-work-in-every-simulator)
- [Policies that come with the simulators](#policies-that-come-with-the-simulators)
- [Adding a simulator](#adding-a-simulator)

## The interface

```python
import surgkit

env = surgkit.make("surrol/NeedlePick-v0")       # "<simulator>/<task>"
obs, info = env.reset(seed=0)
for _ in range(100):
    action = env.oracle_action()                 # the simulator's scripted expert, where it has one
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

Every simulator gives the same things:

| | |
|---|---|
| observation | `{"images": {name: uint8 (H, W, 3)}, "state": {name: float32 1-D}, "instruction": str}` |
| action | `float32 (dim,)`; `env.spec.action` names its fields, bounds and meaning |
| `info["success"]` | `True`/`False` where the task defines success; **absent** where it does not |
| `info["metrics"]` | task-specific numbers (position error in mm, ...) |
| seeding | `reset(seed=n)` reproduces an episode wherever the simulator allows it |

```bash
surgkit list simulators            # which are usable here
surgkit list tasks                 # all 82 task ids, robots, cameras, whether an expert exists
surgkit info surrol/NeedlePick-v0  # observation and action layout as JSON
surgkit run surrol/NeedlePick-v0 --policy oracle --episodes 20 --record runs/demo
```

Options for a simulator go to `make` as keyword arguments
(`surgkit.make("surrol/NeedlePick-v0", images=False)`) or on the command line
as `--env-kwargs '{"images": false}'`.

## What is supported

| Simulator | Engine | Robots | Tasks | Scripted expert | Success defined | SurgKit status |
|---|---|---|---|---|---|---|
| [SurRoL](#surrol) | PyBullet | dVRK PSM, ECM | 10 | all 10 | 9 of 10 | **verified** on a real installation |
| [ORBIT-Surgical](#orbit-surgical) | Isaac Sim 4.1 / Isaac Lab 1.x | dVRK PSM, STAR | 54 ids (9 families × 6 controllers) | no | Lift family only | written from source, not yet run on a real installation |
| [SonoGym](#sonogym) | Isaac Sim 4.5 / Isaac Lab 2.1 | KUKA Med14, Franka FR3 | 3 | no | by thresholds you state | written from source, not yet run on a real installation |
| [Isaac for Healthcare](#isaac-for-healthcare) | Isaac Sim 6.2 / Isaac Lab 3.0 + Arena | dVRK, Franka, SO-ARM101, Unitree G1/H2, catheter | 13 scenes | no | where the scene has a success term | written from source, experimental |
| `toy` | NumPy | point tool | 2 | yes | yes | built in, for tutorials and tests |

"Verified" means the adapter is exercised against a real installation by the
integration tests in `tests/`. The three Isaac-based adapters are written from
the upstream source at a stated commit and tested against stand-ins that
reproduce the upstream call signatures and boot order. They have not been run
against a real installation, because starting Isaac Sim requires accepting
NVIDIA's licence, which only you can do. Treat them as a starting point and
expect to adjust details on first contact.

## SurRoL

[github.com/med-air/SurRoL](https://github.com/med-air/SurRoL) · written against `main` @ `a903fa6` · 10 tasks, each with a scripted expert.

```bash
git clone -b main https://github.com/med-air/SurRoL.git      # `main`, not the default branch
python3.10 -m venv ~/envs/surrol
~/envs/surrol/bin/pip install -U pip                         # old pips try to compile SciPy
~/envs/surrol/bin/pip install -e ./SurRoL "numpy<2"
export SURGKIT_SURROL_PYTHON=~/envs/surrol/bin/python
surgkit run surrol/NeedlePick-v0 --episodes 5                # expect success 100%
```

Tasks: `NeedleReach`, `GauzeRetrieve`, `NeedlePick`, `PegTransfer` (one PSM);
`NeedleRegrasp`, `BiPegTransfer` (two PSMs); `ECMReach`, `MisOrient`,
`StaticTrack`, `ActiveTrack` (endoscope arm), all `-v0`.

What the adapter handles, which you would otherwise meet one by one:

- The repository's default branch (`SR-VPPV`) is a different project. The
  classic task suite is on `main`.
- SurRoL uses the pre-0.26 gym API. The adapter instantiates the task classes
  directly, so the installed `gym` version does not matter.
- SurRoL calls `np.float`, removed in NumPy 1.24; the adapter restores the
  alias. `ActiveTrack-v0` additionally calls `ndarray.ptp`, removed in NumPy 2,
  hence `numpy<2`.
- Upstream seeding is a no-op (tasks draw from the global `np.random`). The
  adapter seeds it in `reset(seed=...)`, which makes episodes reproducible.
- Tasks return state only. The adapter adds the rendered view as
  `images["scene"]` (480 × 640); pass `images=False` to skip rendering when a
  policy does not look at it (about 2× faster: 15 instead of 29 ms per step on
  our machine).
- Rendering uses EGL and needs no display.
- `ActiveTrack-v0` defines no success; SurgKit reports its return only.

Options: `images`, `terminate_on_success`, `max_episode_steps`, `instruction`.

Reference numbers (50 episodes per cell, seeds 0–49) are in
[`docs/results/`](results); for example the scripted expert succeeds in
100 % of `NeedlePick` episodes and in 88 % of `MisOrient` episodes, and the
random and zero policies in none. See [evaluation.md](evaluation.md).

## ORBIT-Surgical

[orbit-surgical.github.io](https://orbit-surgical.github.io/) · written against `6e47534` · 54 task ids.

Install Isaac Sim 4.1 and Isaac Lab 1.x, then ORBIT-Surgical with its
`./orbitsurgical.sh`, as the upstream README describes. Then:

```toml
[simulators.orbit-surgical]
python = "~/envs/orbit-surgical/bin/python"     # the interpreter of that Isaac Lab environment
startup_timeout = 1200
env = { OMNI_KIT_ACCEPT_EULA = "YES" }           # only after reading NVIDIA's licence
```

- **Success.** Upstream defines no success signal for its tasks. The adapter
  reports `info["success"]` for the Lift family using the same term
  (`object_reached_goal`) that upstream's own data collector uses; for the
  other families success is absent, and a study has to define it.
- **Cameras.** Upstream tasks do not put cameras in the observation. The
  adapter exposes whatever camera sensors the scene has; most scenes have none.
- One environment instance per process (`num_envs = 1`), as everywhere in SurgKit.

## SonoGym

[sonogym.github.io](https://sonogym.github.io/) · written against `e67be58` · robotic ultrasound on patient CT models · 3 tasks: guidance, guided surgery, reconstruction.

Install Isaac Lab 2.1, then `pip install -e source/spinal_surgery
--no-dependencies` and download the assets and ultrasound models as the
upstream README describes. Then:

```toml
[simulators.sonogym]
python = "~/envs/sonogym/bin/python"
cwd = "~/src/SonoGym"                            # SonoGym resolves its assets from here
startup_timeout = 1200
env = { OMNI_KIT_ACCEPT_EULA = "YES" }
```

- Settings (`patients`, `us`, ...) are read from YAML when the task module is
  imported, so they are fixed for the life of a worker; start another
  environment to change them.
- **Success.** Upstream has no success flag and `terminated` is always false.
  The adapter reports task errors in `info["metrics"]` (`pos_err_mm`,
  `rot_err_deg`, ...) and reports success only if you pass
  `success_thresholds={...}`. State the thresholds in anything you publish.
- With upstream's default yaw limit (3.0 rad) the guidance goal (3.14 rad) is
  out of reach; `fix_yaw_limit=True` (default) raises it to 3.5 rad. Set it to
  `False` to reproduce upstream numbers.
- The environments call `wandb.init()`; the adapter puts wandb in disabled mode.

Options: `us`, `patients`, `gain`, `overrides`, `success_thresholds`,
`fix_yaw_limit`, `device`, `headless`.

Recorded SonoGym episodes are also part of Open-H
(`Ultrasound/balgrist/sonogym_open_h_us_guidance_l1` … `l5`); see
[dataset.md](dataset.md#open-h-embodiment).

## Isaac for Healthcare

[isaac-for-healthcare.github.io](https://isaac-for-healthcare.github.io/) · written against `i4h-workflows` v0.10.0 · 13 scenes.

Install `i4h-workflows` with its `./setup.sh`. A task id is a scene name of
the `i4h_arena` package, e.g. `i4h/panda_phantom`.

```toml
[simulators.i4h]
python = "~/envs/i4h/bin/python"
startup_timeout = 1800
env = { OMNI_KIT_ACCEPT_EULA = "YES" }
```

Scenes: `three_psm_chole`, `liver_reach_retract` (surgery); `panda_phantom`,
`ultrasound_probe_reach` (ultrasound); `endoluminal_navigation`,
`endoluminal_navigation_arm`, `endoluminal_aorta_fluoroscopy` (catheter);
`soarm_scissors`, `g1_trocar`, `g1_cart`, `g1_tray`, `g1_tablecloth`,
`h2_tablecloth` (operating-room assistance and logistics).

- **Experimental.** i4h changed its layout in 0.8.0 (the `robotic_surgery` and
  `robotic_ultrasound` trees are gone), and the adapter follows the boot
  sequence of two upstream scripts from v0.10.0. Expect to pass scene-specific
  options through `scene_args={...}`.
- Success is read from the scene's `success` termination term where one exists.
- Upstream states that results are not reproducible across runs or hosts at a
  fixed seed. Report more seeds and say so.

## Stress tests that work in every simulator

Perturbations are wrappers around an environment, defined once and applicable
to all of them:

```python
from surgkit import wrappers

env = surgkit.make("surrol/PegTransfer-v0")
env = wrappers.ActionNoise(env, sigma=0.05)            # noisy actuation
env = wrappers.ActionDelay(env, steps=2)              # control latency
env = wrappers.ImageOcclusion(env, fraction=0.2)      # blood, smoke, a tool in the way
```

Also: `ImageNoise`, `ImageBrightness`, `StateNoise`, `InstructionOverride`,
`TimeLimit`, `PerceptionOverlay`. In a benchmark file they are listed by name
and crossed with tasks and policies; see [evaluation.md](evaluation.md).

## Policies that come with the simulators

For an inference-only study it matters which simulators already have
something to evaluate. As of December 2026:

| Simulator | What is released |
|---|---|
| SurRoL | scripted experts for all 10 tasks (`--policy oracle`); no learned checkpoints |
| ORBIT-Surgical | six state-machine scripts upstream; no learned checkpoints |
| SonoGym | training data on Hugging Face; no checkpoints upstream |
| Isaac for Healthcare | five scene-specific policy checkpoints on Hugging Face: `nvidia/Liver_Scan_Pi0_Cosmos_Rel` (π0, scene `panda_phantom`), `nvidia/GR00T-N1.5-RL-Rheo-AssembleTrocar` (`g1_trocar`), `nvidia/GR00T-N1.6-Rheo-Sim-PushCart` (`g1_cart`), `nvidia/GR00T-N1.6-Rheo-PickNPlaceTray` (`g1_tray`), `nvidia/SO_ARM_Starter_Gr00tN17` (`soarm_scissors`) |

GR00T-H and the Cosmos-H world models are trained on real-robot data, not on
any of these simulators; see [foundation_models.md](foundation_models.md).

## Adding a simulator

A simulator is one file with two classes (a backend that lists tasks and
makes environments, and the environment) plus one registry entry. It can live
in your own package. See [`examples/07_add_a_simulator.py`](../examples/07_add_a_simulator.py)
and [architecture.md](architecture.md).
