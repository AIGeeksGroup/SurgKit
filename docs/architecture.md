# Architecture

## The problem SurgKit solves

A researcher who wants to run *model X* in *simulator Y* today faces three
unrelated obstacles:

1. **They cannot be installed together.** ORBIT-Surgical needs Isaac Sim 4.1,
   SonoGym 4.5, Isaac for Healthcare 6.2 on Python 3.12; SurRoL needs classic
   `gym` and NumPy < 2; GR00T-H pins PyTorch 2.7 on Python 3.10; Biomni needs
   Python ≥ 3.11.
2. **They do not speak the same language.** Every simulator has its own
   observation dictionary, action convention, episode API, seeding behaviour
   and idea of "success" (several have none).
3. **Results are not comparable.** Each project ships its own evaluation
   script, with its own seeds, episode counts and metrics.

SurgKit addresses them with three layers, in the same order.

```
                your script / surgkit CLI / benchmark TOML
                              │
   ┌──────────────────────────┴───────────────────────────┐
   │  3. eval      rollout · evaluate · benchmark · stats │   comparable results
   ├──────────────────────────────────────────────────────┤
   │  2. core      SurgEnv · Policy · WorldModel ·        │   one language
   │               Perception · Reasoner · Agent · specs  │
   ├──────────────────────────────────────────────────────┤
   │  1. remote    worker processes · wire protocol       │   incompatible installs
   └───────┬──────────────┬──────────────┬────────────────┘
           │              │              │
      SurRoL env    Isaac Lab env    GR00T-H env   …   (one environment each)
```

## Layer 1: one process per backend

`surgkit.make("sonogym/…")` looks up where SonoGym lives (see
[quickstart.md](quickstart.md#telling-surgkit-where-a-backend-is)). If that is another
interpreter, SurgKit starts `python -m surgkit.remote.worker` with it, waits
for the worker to report its port, and returns a `RemoteEnv` proxy that
implements the same `SurgEnv` interface as a local environment. Frameworks
work the same way through `surgkit.load`.

Design decisions:

- **The core is NumPy-only and supports Python 3.8+**, because it is imported
  *inside every backend's environment*. The launcher puts SurgKit's source on
  the worker's `PYTHONPATH`, so the backend environment needs no installation
  step and can never drift from the client's version.
- **Own wire format, no pickle.** A message is a magic number, a JSON header
  and raw array buffers. It is the same on every Python and NumPy version on
  both ends (pickled arrays are not), and a server never executes what it
  receives. Measured cost: 0.6 ms per step for an observation with a 0.9 MB
  camera frame, against 15 – 30 ms for a SurRoL step.
- **Workers die with their parent.** A worker exits when its client
  disconnects, so an interrupted script leaves no orphaned Isaac Sim holding a
  GPU. Each worker gets a random token; it accepts no other client.
- **Errors keep their meaning.** An exception in the worker is re-raised in
  the client as `RemoteError` with the original type, message and traceback.
  A worker that fails to start reports the import error and the tail of its log.
- **One environment instance per `SurgEnv`.** GPU simulators can run thousands
  of copies in one process; SurgKit deliberately uses one, because evaluation
  needs per-episode seeds, per-episode success and recordings, and because
  every policy server in this field is single-stream. Throughput comes from
  running benchmark shards in parallel (`surgkit bench --shard i/n`).

## Layer 2: one language

### Observation

```python
obs = {
    "images": {"scene": uint8 (H, W, 3), ...},      # named cameras, RGB
    "state":  {"tip_position": float32 (3,), ...},  # named 1-D vectors
    "instruction": "pick up the needle ...",        # the task in words
}
```

Nothing is concatenated or renamed behind your back: the adapter keeps the
simulator's own names, and `env.spec` lists them with shapes. An ultrasound
image is an image; a depth map is an image; everything else is a state vector.

### Action

A float32 vector of `env.spec.action.dim` numbers, or a chunk `(T, dim)` of
future actions. `ActionSpec` records bounds, what each slice means
(`ActionField`) and the control convention (`delta_position`, `joint_position`,
…). SurgKit does **not** convert between conventions on its own: turning a
model's absolute end-effector targets into a simulator's delta actions is a
modelling decision, so it is an explicit `action_transform` on the policy
adapter, visible in your config.

### Episode

Gymnasium's calling convention, whatever the simulator uses internally:

```python
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(action)
```

Two conventions on `info`:

- `info["success"]` is a bool **if and only if the simulator defines
  success**. Absent means unknown, and the statistics treat it as unknown
  rather than as failure. SurgKit never invents a success criterion; where
  upstream has none (ORBIT-Surgical outside Lift, SonoGym), you supply
  thresholds explicitly and they appear in your config.
- `info["metrics"]` is a flat dict of floats (tracking error in mm, coverage,
  safety flags, …) that the evaluation aggregates automatically.

`reset(seed=s)` makes the episode reproducible wherever the simulator allows
it, including in simulators whose own seeding is a no-op (SurRoL).

### Framework roles

A framework plays one role, and each role is one small interface:

| Role | Interface | Built in |
|---|---|---|
| `Policy` | `act(obs) -> action or chunk` | GR00T-H; `oracle`, `random`, `zero` |
| `WorldModel` | `generate(frames, actions) -> frames` | Cosmos-H-Surgical-Simulator |
| `Perception` | `predict(image) -> {name: array}` | MONAI bundles, NV-Segment, Cosmos-Tokenizer-Surg |
| `Reasoner` | `ask(image, question) -> Answer` | NV-Reason |
| `Agent` | `run(task) -> AgentResult` | pi, Biomni |

`Perception` and `Reasoner` take an array or the path of a file: a medical
volume's spacing and orientation live in its file, so the file is what the
model should be given. A path crosses the process bridge as text.

A released checkpoint is loaded by its Hugging Face id
(`surgkit.load("nvidia/NV-Segment-CT")`): the model catalogue
(`surgkit.models`) maps the id to the adapter that runs it and records, per
model, whether that adapter has been run on the real weights.

Roles compose through the same two objects, environments and observations:

- `wrappers.PerceptionOverlay(env, perception, camera)` adds a perception
  model's outputs to every observation, so a policy can consume a MONAI mask
  like any camera;
- `WorldModelEnv(world_model, …)` presents a world model as a `SurgEnv`, so a
  policy can be evaluated "in imagination" with the same code, seeds and
  statistics as in a physics simulator;
- `surgkit_tools()` hands the task catalogue and the evaluation function to an
  agent as callable tools, and the bundled Agent Skill teaches a command-line
  agent (pi) to drive the `surgkit` command.

### Wrappers

Perturbations (`ImageNoise`, `ImageBrightness`, `ImageOcclusion`, `StateNoise`,
`ActionNoise`, `ActionDelay`, `InstructionOverride`) are defined on the
canonical observation and action. One definition therefore applies to every
simulator, which is what makes "robustness to X" comparable across them.

## Layer 3: comparable results

- `rollout` runs one episode; it executes action chunks open loop for
  `n_action_steps` and times policy and simulator separately.
- `evaluate` runs N episodes with seeds `base_seed … base_seed + N − 1`. Every
  policy sees the same episodes, so comparisons are **paired**.
- `surgkit bench config.toml` runs a grid *environment × policy ×
  perturbation*, appending one JSON line per episode. It resumes after an
  interruption, extends when you raise `episodes`, and shards across machines.
  A crashed episode is recorded as an error and excluded from the rates; it
  never counts as a failure or a success.
- `surgkit.eval.stats`: Wilson intervals for success rates, bootstrap
  intervals for continuous metrics, exact McNemar and paired bootstrap for
  paired comparisons, Holm correction across a family of tests.
- `oracle`, `random` and `zero` are ordinary policies, so every table can be
  bracketed by an upper and two lower reference rows at no extra effort.

See [evaluation.md](evaluation.md).

## Extending

- A simulator: implement `SimulatorBackend` (`tasks`, `make`) and a `SurgEnv`,
  register a `SimulatorEntry`. Complete example in under 100 lines:
  [`examples/07_add_a_simulator.py`](../examples/07_add_a_simulator.py).
- A framework: subclass the role's base class and register a `FrameworkEntry`.
- Either can ship as a separate package through the entry-point groups
  `surgkit.simulators` and `surgkit.frameworks`; nothing in SurgKit changes.

Two rules keep the system working: import the backend's packages inside
`make` / `__init__`, never at module level (so that `surgkit list` and the
registry work without the backend installed), and return observations built
with `surgkit.make_obs` (so that `surgkit.check_obs(obs, env.spec)` holds).
