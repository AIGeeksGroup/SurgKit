# Backends: installing them and telling SurgKit where they are

SurgKit itself needs only NumPy. Each simulator and framework is installed
**in its own environment**, following its own instructions, and SurgKit talks
to it through a worker process. You never have to make two backends agree on
a Python, PyTorch or Isaac Sim version, which in practice they do not:

| Backend | Python | Core stack it pins |
|---|---|---|
| SurRoL | 3.10 (verified) | PyBullet, classic `gym`, NumPy < 2 |
| ORBIT-Surgical | 3.10 | Isaac Sim 4.1, Isaac Lab 1.x |
| SonoGym | 3.10 | Isaac Sim 4.5, Isaac Lab 2.1 |
| Isaac for Healthcare | 3.12 | Isaac Sim 6.2, Isaac Lab 3.0 + Arena |
| GR00T-H | 3.10 | PyTorch 2.7, flash-attn |
| Cosmos-H-Surgical-Simulator | ≥ 3.10 | Cosmos-Predict2.5, CUDA 12.8 wheels |
| MONAI | 3.10 (verified) | PyTorch |
| Biomni | ≥ 3.11 | LangChain stack, an LLM API |

## How SurgKit finds a backend

For every backend, in this order:

1. arguments to the call: `surgkit.make(id, python="…")` or `address="host:port"`;
2. environment variables `SURGKIT_<NAME>_PYTHON` / `SURGKIT_<NAME>_ADDRESS`
   (`<NAME>` is the backend name in capitals with `-` as `_`, e.g.
   `SURGKIT_ORBIT_SURGICAL_PYTHON`);
3. the config file `~/.config/surgkit/config.toml` (or `$SURGKIT_CONFIG`); a
   complete sample is [`configs/config.example.toml`](../configs/config.example.toml);
4. otherwise the backend is expected in the current environment.

`python` means "start a worker with this interpreter"; SurgKit puts itself on
the worker's path, so **the backend's environment does not need SurgKit
installed**. `address` means "a server is already running there"; start one
with `surgkit serve` inside the backend's environment (on another machine if
you like):

```bash
# on the GPU node, inside the simulator's environment
surgkit serve --kind simulator --id surrol/NeedlePick-v0 --host 0.0.0.0 --port 7000
# on your laptop
SURGKIT_SURROL_ADDRESS=gpu-node:7000 surgkit run surrol/NeedlePick-v0
```

The server speaks an unauthenticated protocol unless `SURGKIT_WORKER_TOKEN` is
set on both sides; bind it to a trusted network only.

Check the result at any time:

```bash
surgkit doctor            # what is reachable, and what to do about the rest
surgkit info surrol/NeedlePick-v0   # create the environment, print its spec
```

## Verification status

"Verified" means the adapter is exercised against a real installation by the
integration tests in `tests/`. The other adapters are written from the
upstream source at the stated commit and are tested against stand-ins that
reproduce the upstream call signatures, wire protocol and boot order; they
have not yet been run against a real installation. Treat them as a starting
point and expect to adjust details on first contact.

| Backend | Status | Written against |
|---|---|---|
| SurRoL | **verified** (all 10 tasks, 20 integration tests) | `main` @ `a903fa6` |
| MONAI | **verified** (`endoscopic_tool_segmentation` v0.6.2, MONAI 1.6.2) | MONAI ≥ 1.3 |
| ORBIT-Surgical | stand-in only | `6e47534` |
| SonoGym | stand-in only | `e67be58` |
| Isaac for Healthcare | stand-in only, experimental | `i4h-workflows` v0.10.0 |
| GR00T-H | stand-in only (in-process fake and a fake server speaking the real ZMQ/msgpack protocol) | `d8369db` |
| Cosmos-H-Surgical-Simulator | stand-in only | `33ddd5e` |
| Biomni | stand-in only | v0.0.8 @ `7748868` |

---

## Simulators

### SurRoL

[github.com/med-air/SurRoL](https://github.com/med-air/SurRoL) · PyBullet · dVRK PSM and ECM · 10 tasks, each with a scripted expert.

```bash
git clone -b main https://github.com/med-air/SurRoL.git      # `main`, not the default branch
python3.10 -m venv ~/envs/surrol
~/envs/surrol/bin/pip install -U pip                         # old pips try to compile SciPy
~/envs/surrol/bin/pip install -e ./SurRoL "numpy<2"
export SURGKIT_SURROL_PYTHON=~/envs/surrol/bin/python
surgkit run surrol/NeedlePick-v0 --episodes 5                # expect success 100%
```

Things the adapter handles, which you would otherwise meet one by one:

- The repository's default branch (`SR-VPPV`) is a different project. The
  classic task suite is on `main`.
- SurRoL uses the pre-0.26 gym API. The adapter instantiates the task classes
  directly, so the installed `gym` version does not matter.
- SurRoL calls `np.float`, removed in NumPy 1.24; the adapter restores the
  alias. `ActiveTrack-v0` additionally calls `ndarray.ptp`, removed in NumPy 2,
  hence `numpy<2`.
- Upstream seeding is a no-op (tasks draw from the global `np.random`). The
  adapter seeds it in `reset(seed=…)`, which makes episodes reproducible.
- Tasks return state only. The adapter adds the rendered view as
  `images["scene"]` (480 × 640); pass `images=False` to skip rendering when a
  policy does not look at it (about 2× faster: 15 instead of 29 ms per step on
  our machine).
- Rendering uses EGL and needs no display.

Options: `images`, `terminate_on_success`, `max_episode_steps`, `instruction`.

### ORBIT-Surgical

[orbit-surgical.github.io](https://orbit-surgical.github.io/) · Isaac Sim 4.1 + Isaac Lab 1.x · dVRK PSM, STAR · 54 task ids (9 families × 6 controller variants).

Install Isaac Sim 4.1 and Isaac Lab 1.x, then ORBIT-Surgical with its
`./orbitsurgical.sh`, as described in the upstream README. Then:

```toml
[simulators.orbit-surgical]
python = "~/envs/orbit-surgical/bin/python"     # the interpreter of that Isaac Lab environment
startup_timeout = 1200
env = { OMNI_KIT_ACCEPT_EULA = "YES" }           # only after reading NVIDIA's licence
```

- **Success.** Upstream defines no success signal for its tasks. The adapter
  reports `info["success"]` for the Lift family using the same term
  (`object_reached_goal`) that upstream's own data collector wires in; for the
  other families success is absent (unknown) and a study has to define it.
- **Cameras.** Upstream tasks do not put cameras in the observation. The
  adapter exposes whatever camera sensors the scene has; most scenes have none.
- One environment instance per process (`num_envs = 1`), as everywhere in SurgKit.

### SonoGym

[sonogym.github.io](https://sonogym.github.io/) · Isaac Sim 4.5 + Isaac Lab 2.1 · robotic ultrasound on patient CT models · 3 tasks (guidance, guided surgery, reconstruction).

Install Isaac Lab 2.1, then `pip install -e source/spinal_surgery
--no-dependencies` and download the assets and ultrasound models as described
in the upstream README. Then:

```toml
[simulators.sonogym]
python = "~/envs/sonogym/bin/python"
cwd = "~/src/SonoGym"
startup_timeout = 1200
env = { OMNI_KIT_ACCEPT_EULA = "YES" }
```

- Settings (`patients`, `us`, …) are read from YAML when the task module is
  imported, so they are fixed for the life of a worker; start another
  environment to change them.
- **Success.** Upstream has no success flag and `terminated` is always false.
  The adapter reports task errors in `info["metrics"]` (`pos_err_mm`,
  `rot_err_deg`, …) and reports success only if you pass
  `success_thresholds={…}`. State the thresholds in anything you publish.
- With upstream's default yaw limit (3.0 rad) the guidance goal (3.14 rad) is
  out of reach; `fix_yaw_limit=True` (default) raises it to 3.5 rad. Set it to
  `False` to reproduce upstream numbers.
- The environments call `wandb.init()`; the adapter puts wandb in disabled mode.

Options: `us`, `patients`, `gain`, `overrides`, `success_thresholds`,
`fix_yaw_limit`, `device`, `headless`.

### Isaac for Healthcare

[isaac-for-healthcare.github.io](https://isaac-for-healthcare.github.io/) · Isaac Sim 6.2 + Isaac Lab 3.0 + Arena · surgical, ultrasound, endoluminal and hospital-logistics scenes.

Install `i4h-workflows` with its `./setup.sh`. A task id is a scene name of
the `i4h_arena` package, e.g. `i4h/panda_phantom`.

```toml
[simulators.i4h]
python = "~/envs/i4h/bin/python"
startup_timeout = 1800
env = { OMNI_KIT_ACCEPT_EULA = "YES" }
```

- **Experimental.** i4h changed its layout in 0.8.0 (the `robotic_surgery` and
  `robotic_ultrasound` trees are gone), and the adapter follows the boot
  sequence of two upstream scripts from v0.10.0. Expect to pass scene-specific
  options through `scene_args={…}`.
- Success is read from the scene's `success` termination term where one exists.
- Upstream states that results are not reproducible across runs or hosts at a
  fixed seed. Report more seeds and say so.

---

## Frameworks

### MONAI

[project-monai.github.io](https://project-monai.github.io/) · role: **perception**.

```bash
python3 -m venv ~/envs/monai
~/envs/monai/bin/pip install monai torch huggingface_hub pillow fire
export SURGKIT_MONAI_PYTHON=~/envs/monai/bin/python
```

```python
segmenter = surgkit.load("monai", bundle="endoscopic_tool_segmentation")
segmenter.predict(frame)      # {"mask": uint8 (H, W), "probability": float32 (H, W)}
```

Any Model Zoo bundle with a segmentation network works; the bundle is
downloaded on first use. The adapter runs the bundle's own preprocessing
(verified identical to the bundle's inference pipeline on the same image) and
handles 2-D frames as well as 3-D volumes (sliding window).

Zoo bundles are trained on real clinical data. On simulator renderings they
are out of distribution; measure before relying on them.

### GR00T-H

[github.com/NVIDIA-Medtech/GR00T-H](https://github.com/NVIDIA-Medtech/GR00T-H) · role: **policy** (vision-language-action).

Install as upstream describes (`uv sync --python 3.10`); the weights are
gated on Hugging Face and need your own account and licence acceptance.
Two ways to connect:

```python
# a) GR00T-H's own server (gr00t/eval/run_gr00t_server.py), which you start yourself
policy = surgkit.load("groot-h", where="local", host="gpu-node", port=5555, cameras={…}, state={…})
# b) a SurgKit worker in the GR00T-H environment (set SURGKIT_GROOT_H_PYTHON)
policy = surgkit.load("groot-h", model_path="/ckpts/my-finetune", cameras={…}, state={…})
```

What you must supply, because no adapter can guess it:

- **A checkpoint fine-tuned for the simulator.** At the time of writing no
  public GR00T-H checkpoint was trained on any of the four simulators. The
  base model does not know their cameras, state layout or action convention,
  so zero-shot numbers measure the mismatch, not the model.
- **The mappings** between the model's modality keys and the environment:
  `cameras`, `state`, `action_keys`, and if the model's action convention
  differs from the simulator's (absolute targets vs deltas), `action_transform`.

See [`examples/06_groot_h_policy.py`](../examples/06_groot_h_policy.py).

### Cosmos-H-Surgical-Simulator

[github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator) · role: **world model** (kinematic actions → surgical video).

Install as upstream describes (`uv sync --extra=cu128`, `hf auth login`, then
download the checkpoint; plan for tens of GB).

```toml
[frameworks.cosmos-h]
python = "~/envs/cosmos-h/bin/python"
cwd = "~/src/Cosmos-H-Surgical-Simulator"      # the pipeline must run from the repository root
```

- The model consumes 12 actions per call, each a 44-dimensional vector in a
  specific encoding (relative motion, 6-D rotation, z-scored with the training
  dataset's statistics, zero-padded). Raw simulator actions are not that. Pass
  an `action_encoder`; `surgkit.frameworks.cosmos_h` has the building blocks
  (`zscore_encoder`, `prepare_actions`).
- There is no text prompt and no notion of task success; see
  [`WorldModelEnv`](../src/surgkit/world_env.py) for how SurgKit handles both.

### Biomni

[biomni.stanford.edu](https://biomni.stanford.edu/) · role: **agent**.

```bash
pip install biomni      # in its own environment; needs an LLM API key
```

```python
from surgkit.frameworks.biomni import surgkit_tools

agent = surgkit.load("biomni", tools=surgkit_tools())
result = agent.run("Which SurRoL tasks does the scripted expert fail on under action delay?")
```

- **Biomni executes model-written code in the process it runs in, with no
  sandbox.** Run it in a container or a throwaway VM and reach it by `address`.
  Do not point it at a machine holding credentials or data you care about.
- By default the adapter skips the ~11 GB data-lake download
  (`download_data_lake=False`), which is not needed for robotics tasks.
- Biomni's bundled datasets have mixed licences; check `commercial_mode`
  before commercial use.
- `surgkit_tools()` gives the agent two functions: list the task catalogue and
  run an evaluation.
