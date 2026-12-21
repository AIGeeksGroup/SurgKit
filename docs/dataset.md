# Datasets

SurgKit reads recorded robot trajectories from three sources through one
`Dataset` interface, and evaluates policies against them without a simulator.

- [The interface](#the-interface)
- [Open-H-Embodiment](#open-h-embodiment)
  - [Browse the catalogue](#browse-the-catalogue)
  - [Download a part](#download-a-part)
  - [Load it](#load-it)
  - [What to expect inside](#what-to-expect-inside)
- [Any LeRobot dataset](#any-lerobot-dataset)
- [Recording your own](#recording-your-own)
- [Open-loop evaluation](#open-loop-evaluation)

Install the optional readers first: `pip install -e ".[data]"` (pyarrow,
pillow, imageio with ffmpeg, huggingface_hub).

## The interface

```python
dataset = ...                       # from any of the three sources below
len(dataset), dataset.spec          # number of episodes; the observation/action layout
episode = dataset[0]
episode.actions                     # float32 (T, dim)
episode.obs(t)                      # the observation at step t, in SurgKit's usual form
episode.frames("endoscope")         # uint8 (T, H, W, 3), decoded on demand
episode.instruction, episode.meta
episode.release()                   # drop decoded arrays to free memory
```

An observation here is exactly what a simulator returns (`images`, `state`,
`instruction`), so a policy cannot tell a recorded episode from a live one.
Episodes are loaded lazily: opening a dataset reads only its metadata.

## Open-H-Embodiment

[nvidia/PhysicalAI-Robotics-Open-H-Embodiment](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment)
is the largest public collection of medical-robot demonstrations: surgical
robots, robotic ultrasound and endoscopy from 24 institutions, released under
CC-BY-4.0. It is what GR00T-H and the Cosmos-H world models are trained on.

It is **not one dataset**. It is one Hugging Face repository holding 165
separate LeRobot v2.1 datasets, about 4.5 TB in total, which differ in robot,
cameras, state and action layout. SurgKit therefore ships a catalogue of all
of them and lets you fetch exactly the part you need.

| | Sub-datasets | Episodes | Hours |
|---|---|---|---|
| Surgical | 84 | 96,240 | 690 |
| Ultrasound | 73 | 21,058 | 54 |
| Endoscopy | 8 | 6,099 | 30 |
| **All** | **165** | **123,397** | **774** |

(From each sub-dataset's own metadata on 2026-12-20; three sub-datasets
declare no counts and contribute none.)

### Browse the catalogue

The catalogue is shipped with SurgKit, so browsing downloads nothing:

```bash
surgkit open-h list                          # all 165
surgkit open-h list suturing                 # paths containing "suturing"
surgkit open-h list --category Ultrasound
surgkit open-h list --robot dvrk             # by declared robot type
surgkit open-h info Surgical/hamlyn/tissue_lifting      # cameras, action and state features, size
```

```python
from surgkit import open_h

for entry in open_h.find(robot="versius"):
    print(entry["path"], entry["episodes"], entry["hours"], entry["cameras"])
```

Each entry has `path`, `category`, `institution`, `robot_type`, `fps`,
`episodes`, `frames`, `hours`, `cameras`, `actions`, `states`, and whether
SurgKit can read it (`readable`).

### Download a part

```bash
surgkit open-h download Surgical/hamlyn/tissue_lifting --dest /data/open-h --episodes 2
```

fetches that sub-dataset's metadata and its first two episodes (a few
megabytes), into the same directory layout as the repository. Files already
present are skipped, so raising `--episodes` later only fetches the rest.
`--camera observation.images.color` limits the videos to one camera.

```python
open_h.download("Surgical/hamlyn/tissue_lifting", "/data/open-h", episodes=[0, 5, 9])
```

To mirror a whole sub-dataset, use Hugging Face's own downloader into the
same directory; SurgKit reads what it finds:

```bash
hf download nvidia/PhysicalAI-Robotics-Open-H-Embodiment --repo-type dataset \
    --include "Surgical/hamlyn/tissue_lifting/*" --local-dir /data/open-h
```

### Load it

```python
dataset = open_h.load("Surgical/hamlyn/tissue_lifting", "/data/open-h")
```

By default the dataset contains the episodes that are on disk and the cameras
whose videos are there, so a partial download just works. The action is the
feature `action`, or, for the eight sub-datasets that have no combined
action, all of their action features concatenated; name the ones you want
with `action=[...]`:

```python
dataset = open_h.load(
    "Surgical/jhu/lcsr/smarts/SurgSync-multitask/P1", "/data/open-h",
    action=["action.psm1.pose.position.x", "action.psm1.pose.position.y", "action.psm1.pose.position.z"],
)
dataset.spec.action.fields      # one named field per feature
```

### What to expect inside

Read from real downloads of four sub-datasets, one from each kind:

| Sub-dataset | Robot | Steps (ep. 0) | Rate | Action | Cameras |
|---|---|---|---|---|---|
| `Surgical/hamlyn/tissue_lifting` | dVRK | 115 | 15 Hz | 16-D | 4 (480 × 848 and 480 × 640) |
| `Ultrasound/balgrist/sonogym_open_h_us_guidance_l1` | KUKA Med14, simulated in SonoGym | 179 | 120 Hz | 7-D | 1 ultrasound image (200 × 150) |
| `Endoscopy/cuhk/openh_dataset_full/track_orange_lesion` | two-motor endoscope | 310 | 20 Hz | 2-D | 1 (480 × 640) |
| `Surgical/jhu/lcsr/smarts/SurgSync-multitask/P1` | dVRK-Si | 10 | 10 Hz | 71-D in 32 features | 3 (1080 × 1920) |

Each episode carries a task instruction, for example "Move the ultrasound
probe to vertebraL4". In three of the four the number of decoded video frames
equals the number of steps; in the SurgSync episode every video holds 11
frames for 10 steps (see below).

Irregularities you will meet, and what SurgKit does about each:

- **Three sub-datasets declare no LeRobot version** and have no readable
  layout (`Surgical/utenn/benchtop_datasets_round2_with_part_seg`,
  `.../surgical_video_datasets_round2_with_part_seg`,
  `.../surgical_video_datasets_with_tip_pose`). The catalogue marks them
  `readable: False`; loading them is an error that says so.
- **Eight readable ones have no feature named `action`.** Seven (the
  SurgSync sets) split the action over per-quantity features
  (`action.psm1.joint_position`, ...), which are concatenated in name order
  unless you choose; one (`Surgical/utenn/surgical_video_datasets`) has a
  single `action.label`.
- **Two directory layouts and three video path templates** are in use
  (`data/chunk-000/...` and `data/case-000/...`; videos per chunk, per case,
  or per episode). The catalogue records each sub-dataset's templates.
- **The instruction** is in `meta/tasks.jsonl` for most, in a string feature
  (`instruction.text` for 57, `language_instruction` for 6) for the rest.
  SurgKit looks in both.
- **Metadata and files can disagree.** `SurgSync-multitask/P1` declares
  `observation.meta.psm1.robot_rate` while the data file spells it
  differently. A declared state feature that is missing from the data is
  left out of the dataset (and of its `spec`) with a warning; a missing
  feature that you asked for by name, or a missing action, is an error.
- **A video can hold more frames than the episode has steps.** Episode 0 of
  `SurgSync-multitask/P1` has 10 steps and 11 frames per camera, and its
  timestamps are irregular, so they cannot pair frames with steps. SurgKit
  uses the dataset's own `frame_index` column to pick the frame of each
  step, or drops the surplus at the end where there is no usable index, and
  warns either way.
- **Feature names are not always ASCII**: six CUHK endoscopy sub-datasets
  call their camera `observation.images.endo三`. It works; just copy the name
  from the catalogue rather than typing it.
- **Robot types are free text** (`dvrk`, `dVRK-Si`, `daVinci Surgical
  Robot`, ...; 54 sub-datasets declare none), so `--robot` is a substring
  match, not a taxonomy.
- **All cameras are video**, including depth and segmentation streams, which
  therefore arrive as 8-bit RGB frames.

One thing SurgKit deliberately does not provide: a mapping from Open-H paths
to the dataset names in GR00T-H's training recipe (`open_h/gr00t_h_config.yaml`
lists 58 datasets under 14 embodiment tags). The recipe uses NVIDIA-internal
directory names that do not correspond one-to-one to the published paths, and
a guessed mapping would silently mislabel what a model was trained on. If you
need "the data GR00T-H saw", establish the mapping from the recipe and the
dataset cards yourself, and say how. One we did establish: the embodiment
`hamlyn_dvrk_30hz` was trained on `Surgical/hamlyn/{knot_tying,
needle_grasp_and_handover, peg_transfer, suturing_1, suturing_2,
tissue_retraction}` (their published frame counts add up to exactly the
recipe's Hamlyn total, 544,573, and their `meta/modality.json` is identical
to upstream's); `Surgical/hamlyn/tissue_lifting` has the same layout but is
not in the recipe.

## Any LeRobot dataset

Open-H's reader is the general LeRobot v2.x reader with defaults taken from
the catalogue. For any other dataset in that format:

```python
from surgkit import data

dataset = data.load_lerobot(
    "/data/my_lerobot_dataset",
    action="action",                                    # or a list of features to concatenate
    cameras={"endoscope": "observation.images.endoscope.left"},   # SurgKit name -> feature
    state={"joints": "observation.state"},              # SurgKit name -> feature
    episodes=range(10),
)
```

Defaults: every `observation.images.*` feature is a camera, every numeric
`observation.*` feature is state, and the instruction comes from
`meta/tasks.jsonl` or a string feature. Images stored as files or as video
are both handled. LeRobot v3 (one file for many episodes) is not read yet.

## Recording your own

Any policy in any simulator can be recorded into a dataset:

```bash
surgkit collect surrol/NeedlePick-v0 --policy oracle --episodes 100 --only-successful --out data/needle_pick
```

```python
from surgkit import data

dataset = data.collect(env, policy, "data/needle_pick", episodes=100, only_successful=True)
dataset = data.load("data/needle_pick")      # later
```

The format is one compressed NumPy file per episode plus `dataset.json`
(environment spec, seeds, policy name, success flags), with no dependencies
beyond NumPy. `--no-images` stores states and actions only.

## Open-loop evaluation

Open-loop evaluation shows a policy the observations of a recorded episode
and compares the actions it predicts with the ones that were taken. Nothing
is executed, so it works on real-robot data and needs no simulator: it is how
a model such as GR00T-H can be measured on Open-H.

```bash
surgkit openloop Surgical/hamlyn/tissue_lifting --open-h /data/open-h \
    --policy zero --policy random --policy mean-action
```

```text
open-h/Surgical/hamlyn/tissue_lifting: 2 episodes, action dim 16
policy       episodes  errors  MAE [95% CI]              RMSE    cosine  ms/call
-----------  --------  ------  ------------------------  ------  ------  -------
zero         2         0       0.2924 [0.2881, 0.2967]   0.4136  -       0.00217
random       2         0       0.8691 [0.869, 0.8691]    1.09    -0.047  0.0313
mean-action  2         0       0.05025 [0.048, 0.05251]  0.1103  0.966   0.00181
```

(Real output on two episodes; with two episodes the interval means little.)

The same for a dataset you recorded (`surgkit openloop data/needle_pick
--policy ...`) or any LeRobot dataset (`--lerobot`). In Python:

```python
from surgkit.eval import evaluate_open_loop, hold_policy, mean_action_policy

report = evaluate_open_loop(policy, dataset, stride=8, horizon=16)
report.summary()     # mae, rmse, cosine with intervals; error per action field and per step ahead
```

- `stride` is the number of steps between policy queries; `horizon` limits
  how much of each predicted action chunk is scored.
- **Give `horizon` when a policy predicts chunks.** A policy that returns a
  single action, as the references do, is then scored as holding it for that
  many steps, so every row of the table is compared on the same steps.
  Without it a reference is scored on one step per query and a chunk policy
  on many, and the rows are not comparable.
- **`hold`** (`--policy hold`, `hold_policy("state")`) outputs the current
  state as the action: "stay where you are". Where actions are absolute
  targets in the layout of a recorded state, as in the Hamlyn sub-datasets
  (`--hold-state` names that state; the default is `state`), it is the
  reference to beat, and it is much stronger than `zero` or the mean action.
- **`metrics`** gives errors in physical units over slices of the action,
  because the plain error averages metres, quaternion components and gripper
  angles alike:

  ```bash
  surgkit openloop ... --horizon 50 --metrics '{"position": ["position", 0, 3],
      "rotation": ["quaternion", 3, 7], "gripper": ["scalar", 7, 8]}'
  ```

  `position` is a straight-line distance, `quaternion` the angle in degrees
  between the two orientations (the quaternion's sign and component order do
  not matter), `scalar` a mean absolute error. Which numbers of an action are
  what is the dataset's business: read its card.
- A chunk's `k`-th action normally applies `k` steps after the observation.
  Some models differ (a chunk that starts one step later, or steps by two);
  a policy says so in `action_offsets`, the evaluation compares each action
  with the right recorded step, and the command line scores the references
  on the same steps.
- Errors are reported overall, **per named action field** (position, rotation
  and gripper errors are not comparable, so look at them separately) and **by
  how many steps ahead** an action was predicted.
- Episodes are the unit of analysis: every metric is averaged within an
  episode first and intervals are bootstrapped over episodes.

How to read the numbers:

- **Always include the references.** In the table above the mean action
  already gets MAE 0.05, six times better than predicting no motion: a policy
  must beat that row to show it uses the observation at all. With absolute
  actions `hold` is stronger still; GR00T-H's own numbers next to it are in
  [foundation_models.md](foundation_models.md#measured-on-open-h).
- Errors are in the units of the recorded actions. Compare policies on the
  same dataset, never across datasets.
- A low open-loop error says the policy imitates the demonstrations on states
  the demonstrations visited. It says nothing about recovering from its own
  mistakes; only a closed-loop run ([evaluation.md](evaluation.md)) shows
  that. Do not report open-loop error as task performance.
- If a model was trained on the data you evaluate on, the number is a
  training error. GR00T-H was trained on a subset of Open-H; check what it
  saw before calling a result "held out".
