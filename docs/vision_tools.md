# Vision tools

Models that look at medical images: segment them, describe them, compress
them, generate them. Two families are integrated: NVIDIA's released medical
models and MONAI's Model Zoo.

- [What is supported](#what-is-supported)
- [The two interfaces](#the-two-interfaces)
- NVIDIA models
  - [NV-Segment](#nv-segment) (CT and MRI segmentation)
  - [NV-Reason](#nv-reason) (questions and reports about CT and X-ray)
  - [Cosmos-Tokenizer-Surg](#cosmos-tokenizer-surg) (surgical video tokens)
  - [NV-Generate and NV-Raw2Insights](#nv-generate-and-nv-raw2insights) (no adapter yet)
- MONAI models
  - [MONAI bundles](#monai-bundles)
- [Using a vision model inside a simulator loop](#using-a-vision-model-inside-a-simulator-loop)
- [What the numbers on this page are](#what-the-numbers-on-this-page-are)

## What is supported

```bash
surgkit list models                       # NVIDIA's models: licence, size, level of support, on disk or not
surgkit model nvidia/NV-Segment-CT        # everything about one
surgkit download nvidia/NV-Segment-CT     # fetch the weights (prints the licence first)
```

| Model | What it does | Size | Commercial use | SurgKit support |
|---|---|---|---|---|
| [`nvidia/NV-Segment-CT`](https://huggingface.co/nvidia/NV-Segment-CT) | VISTA3D: 132 structures and lesions in CT, by class or by click | 2.6 GB | yes | **verified** on the released weights |
| [`nvidia/NV-Segment-CTMR`](https://huggingface.co/nvidia/NV-Segment-CTMR) | VISTA3D for CT and MRI, body and brain | 1.7 GB | **no** | adapter (same code path); not run on the weights |
| [`nvidia/NV-Reason-CT`](https://huggingface.co/nvidia/NV-Reason-CT) | reports and answers about a chest or abdominal CT volume | 10.7 GB | yes | **verified** on the released weights |
| [`nvidia/NV-Reason-CXR-3B`](https://huggingface.co/nvidia/NV-Reason-CXR-3B) | answers about a chest X-ray | 8.2 GB | **no** | adapter; not run on the weights |
| [`nvidia/Cosmos-Tokenizer-Surg`](https://huggingface.co/nvidia/Cosmos-Tokenizer-Surg) | discrete tokens for surgical video frames | 0.2 GB | yes | **verified** on the released weights |
| [`nvidia/NV-Generate-CT`](https://huggingface.co/nvidia/NV-Generate-CT) | synthetic CT volumes with masks (MAISI) | 18.4 GB | yes | catalogued; use upstream code |
| [`nvidia/NV-Generate-MR`](https://huggingface.co/nvidia/NV-Generate-MR) | synthetic MRI volumes | 2.3 GB | **no** | catalogued; use upstream code |
| [`nvidia/NV-Generate-MR-Brain`](https://huggingface.co/nvidia/NV-Generate-MR-Brain) | synthetic brain MRI volumes | 4.3 GB | yes | catalogued; use upstream code |
| [`nvidia/NV-Raw2insights-MRI`](https://huggingface.co/nvidia/NV-Raw2insights-MRI) | MRI reconstruction from raw k-space | 9.7 GB | yes | catalogued; use upstream code |
| [`nvidia/NV-Raw2Insights-US`](https://huggingface.co/nvidia/NV-Raw2Insights-US) | ultrasound image formation from channel data | 0.01 GB | **no** | catalogued; **no inference code is published** |
| MONAI Model Zoo bundles | segmentation and classification networks, 2-D and 3-D | varies | per bundle | **verified** with two bundles |

"Verified" means the adapter was run on the released weights and real data,
and an integration test in `tests/test_integration_nvidia.py` repeats it.
"Adapter" means the code exists and follows the model card but has not been
run on those weights: the two models concerned are released for
non-commercial research only and were not downloaded onto the machine SurgKit
is developed on. "Commercial use" is what the model card states; read the
card before relying on it.

## The two interfaces

A **perception** model turns an image or volume into named arrays:

```python
model = surgkit.load("nvidia/NV-Segment-CT")
out = model.predict("scan.nii.gz", labels=["spleen"])      # {"mask": uint8 (X, Y, Z)}
```

A **reasoner** answers a question about an image or volume in words:

```python
model = surgkit.load("nvidia/NV-Reason-CT")
answer = model.ask("scan.nii.gz", "Is the spleen enlarged?", region="abdomen")
answer.text, answer.reasoning
```

Both take either an array or the **path of a file**. For medical volumes use
the path: a NIfTI file carries the voxel spacing and orientation the model
needs, an array does not. (An array works too if you pass
`spacing=(dx, dy, dz)` in millimetres.)

From the command line:

```bash
surgkit predict nvidia/NV-Segment-CT scan.nii.gz --kwargs '{"labels": ["spleen", "liver"]}' --out seg.npz
surgkit ask nvidia/NV-Reason-CT scan.nii.gz "Write a structured abdominal CT report." --kwargs '{"region": "abdomen"}'
```

Each model runs in its own environment, started as a worker when you call
`surgkit.load` ([quickstart.md](quickstart.md#telling-surgkit-where-a-backend-is)).
A path is passed to the worker as text, so the worker must see the same file
system, which it does on one machine.

## NV-Segment

VISTA3D, NVIDIA's promptable 3-D segmentation model, in two checkpoints.

```bash
python3.11 -m venv ~/envs/nv-segment
~/envs/nv-segment/bin/pip install torch==2.7.1 torchvision==0.22.1 monai==1.5.1 \
    "transformers==4.50.3" nibabel scipy einops safetensors scikit-image
export SURGKIT_NV_SEGMENT_PYTHON=~/envs/nv-segment/bin/python
surgkit download nvidia/NV-Segment-CT
```

```python
seg = surgkit.load("nvidia/NV-Segment-CT")
seg.label_names                                            # {1: "liver", 3: "spleen", ...}

seg.predict("ct.nii.gz", labels=["spleen", "liver"])       # by class name or id
seg.predict("ct.nii.gz", points=[[130, 229, 31]])          # by a click, in voxel coordinates
seg.predict("ct.nii.gz", labels=[3], save_to="spleen.nii.gz")   # also write a NIfTI mask
```

The result is `{"mask": uint8 (X, Y, Z)}` on the grid of the input volume: 0
is background, any other value the class id (1 for an object given by clicks
alone). For NV-Segment-CTMR, `modality="CT_BODY"`, `"MRI_BODY"` or
`"MRI_BRAIN"` segments every structure the model knows for that modality;
brain MRI must be skull-stripped and normalised first, as its card describes.

Measured with NV-Segment-CT on an abdominal CT of 512 × 512 × 55 voxels from
the Medical Segmentation Decathlon spleen task, on one NVIDIA L4:

| Prompt | Time | GPU memory | Dice against the reference spleen mask |
|---|---|---|---|
| `labels=["spleen"]` | 6.6 s | 2.8 GB | 0.962 |
| `labels=["spleen", "liver"]` | 6.2 s | | 0.962 (spleen) |
| the same volume passed as an array with `spacing=` | 6.9 s | | 0.962 |
| one click at the spleen's centroid | | | 0.956 |

Things to know:

- **Loading a checkpoint executes the Python files inside it** (the
  checkpoints ship their own pipeline). Only load checkpoints you trust.
- **transformers 4.x is required.** Under transformers 5 loading fails
  (`'VISTA3DModel' object has no attribute 'all_tied_weights_keys'`); SurgKit
  turns that into a message saying what to install. This is why NV-Segment
  and NV-Reason-CT need separate environments.
- Click prompts need `scikit-image`. The checkpoint's own click code breaks
  under current PyTorch (it calls `torch.from_numpy` on a tensor); the
  adapter corrects that without touching the checkpoint's files.
- A click is evaluated only in a window around it. The pipeline marks the
  rest of the volume "not evaluated" (255); SurgKit returns it as background.
- The two checkpoints ship Python modules of the same names, so one process
  holds one of them. With the default worker-per-model setup you never notice.
- Without any prompt the model segments its whole default class list, which
  takes much longer.

## NV-Reason

Vision-language models that answer in words.

```bash
python3.11 -m venv ~/envs/nv-reason
surgkit download nvidia/NV-Reason-CT
~/envs/nv-reason/bin/pip install -r ~/.cache/surgkit/models/NV-Reason-CT/requirements.txt \
    torch==2.7.1 torchvision==0.22.1          # the models directory, if you set another one
export SURGKIT_NV_REASON_PYTHON=~/envs/nv-reason/bin/python
```

(The checkpoint's `requirements.txt` pins `transformers==5.6.2` and leaves
`torch` open; `torch==2.7.1` with `torchvision==0.22.1` is the pair it was
run with here. Newer PyTorch broke MONAI's import at the time.)

```python
ct = surgkit.load("nvidia/NV-Reason-CT")

report = ct.ask("ct.nii.gz", "Write a structured abdominal CT report.", region="abdomen", thinking=False)
print(report.text)

answer = ct.ask("ct.nii.gz", "Is the spleen enlarged? Answer briefly.", region="abdomen")
answer.text          # "No."
answer.reasoning     # the model's visible reasoning, when thinking=True (the default)
answer.extras        # new_tokens, truncated, and the model's own <answer> summary if it gave one
```

- `region` is `"chest"` or `"abdomen"` and selects the part of the scan the
  model looks at. Without it a centred crop is used, which the model card
  warns may miss the anatomy.
- Decoding is greedy: the same question gives the same answer.
- Measured in bfloat16 on one L4: 5.5 s to load, 13 GB of GPU memory, a
  322-token abdominal report in 28 s, a short answer in about 10 s.
- **Loading NV-Reason-CT executes the Python files inside the checkpoint**
  (`trust_remote_code=True`; the model cannot be loaded otherwise).

`nvidia/NV-Reason-CXR-3B` takes a chest X-ray image (a file, or a `uint8`
array) through the same call: `surgkit.load("nvidia/NV-Reason-CXR-3B").ask("cxr.png", "Find abnormalities and support devices.")`.
It uses stock transformers classes (the card names transformers 4.56) and
no remote code. This path follows the model card and is tested against a
stand-in only.

**The output is a language model's text about an image.** In the run above
the model wrote a fluent, complete report; nothing in SurgKit checks whether
it is right, and no one should treat it as a reading.

## Cosmos-Tokenizer-Surg

A small (12.6 M parameters) frame autoencoder with a discrete bottleneck for
surgical video: one RGB frame becomes a grid of integer tokens, two per
8 × 8-pixel block, and back. It ships as ONNX graphs for three input sizes and
runs on a CPU.

```bash
python3 -m venv ~/envs/onnx && ~/envs/onnx/bin/pip install onnxruntime numpy pillow
export SURGKIT_COSMOS_TOKENIZER_PYTHON=~/envs/onnx/bin/python     # or install onnxruntime next to SurgKit
surgkit download nvidia/Cosmos-Tokenizer-Surg
```

```python
tok = surgkit.load("nvidia/Cosmos-Tokenizer-Surg")
out = tok.predict(frame)                    # frame: uint8 (H, W, 3), or an image file
out["tokens"]                               # int32 (h, w, 2), each below 64,000
out["reconstruction"]                       # uint8, same shape as the frame
out["psnr"]                                 # reconstruction quality in dB

tok.predict(frame, reconstruct=False)       # tokens only
tok.predict(out["tokens"])                  # tokens back to a frame
```

| Resolution | Encoder input | Token grid |
|---|---|---|
| `540p` | 540 × 960 | 67 × 120 × 2 |
| `720p` | 720 × 1280 | 90 × 160 × 2 |
| `1080p` | 1080 × 1920 | 135 × 240 × 2 |

By default each frame uses the resolution whose height is nearest its own;
`resolution="720p"` forces one. Frames of other sizes are resized first.

Measured on frames of three Open-H sub-datasets, three frames each, CPU:

| Frames | Size | Resolution | PSNR | Time per frame |
|---|---|---|---|---|
| `Surgical/jhu/.../SurgSync-multitask/P1` | 1080 × 1920 | 1080p (native) | 34.9 dB | 2.5 s |
| | | 720p | 33.1 dB | 1.5 s |
| | | 540p | 31.9 dB | 0.9 s |
| `Surgical/hamlyn/tissue_lifting` | 480 × 848 | 540p | 32.0 dB | 0.7 s |
| `Endoscopy/cuhk/.../track_orange_lesion` | 480 × 640 | 540p | 31.8 dB | 0.7 s |

The model card reports 34.61 ± 3.18 dB on NVIDIA's own laparoscopic test
set; the native-resolution figure here agrees with it. The figures for
resized frames include the resampling loss.

One detail the release does not document: the 540p decoder returns only the
top 536 of the 540 rows it was given. SurgKit repeats the last row to fill
the frame, which keeps every pixel in place (resizing instead costs 4 dB).

## NV-Generate and NV-Raw2Insights

These are catalogued and downloadable, without an adapter:

| Model | Upstream | What an adapter would need |
|---|---|---|
| NV-Generate-CT, -MR, -MR-Brain | [NVIDIA-Medtech/NV-Generate-CTMR](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR) | the repository's inference scripts and configs (the cards give no command); up to 80 GB of GPU memory for 512³ CT volumes |
| NV-Raw2insights-MRI | [NVIDIA-Medtech/NV-Raw2insights-MRI](https://github.com/NVIDIA-Medtech/NV-Raw2insights-MRI) | the repository's scripts; raw k-space input, which none of SurgKit's interfaces carries yet |
| NV-Raw2Insights-US | none | **nothing can be written**: the weights are public but no inference code is; the card links only to related work |

`surgkit.load` on any of them raises an error that names the upstream
repository instead of pretending.

## MONAI bundles

[MONAI](https://project-monai.github.io/) is the PyTorch framework for
medical imaging; its [Model Zoo](https://github.com/Project-MONAI/model-zoo) publishes
trained networks as *bundles* (network, weights, pre- and post-processing).
SurgKit runs a bundle as a perception model.

```bash
python3 -m venv ~/envs/monai
~/envs/monai/bin/pip install monai torch nibabel pillow fire huggingface_hub
export SURGKIT_MONAI_PYTHON=~/envs/monai/bin/python
```

```python
# a 2-D bundle on a camera frame (uint8 (H, W, 3))
tools = surgkit.load("monai", bundle="endoscopic_tool_segmentation")
tools.predict(frame)                  # {"mask": uint8 (H, W), "probability": float32 (H, W)}

# a 3-D bundle on a scan: give the file, and the bundle's own pipeline is applied
spleen = surgkit.load("monai", bundle="spleen_ct_segmentation")
spleen.predict("ct.nii.gz")           # mask and probability on the grid of the file
```

The bundle is downloaded on first use (to `~/.cache/surgkit/monai`, or
`bundle_dir=`). Three kinds of input:

- **an RGB frame**: resized and scaled by the bundle's own preprocessing
  (checked to be identical to the bundle's inference pipeline on the same
  image), and the mask is returned at the frame's size;
- **the path of an image or volume file**: the bundle's whole pipeline runs,
  from loading (reorientation, resampling, intensity windowing) through its
  own inferer, and the result is mapped back onto the grid of the file. Use
  this for 3-D bundles;
- **a volume array**: sliding-window inference with no preprocessing. The
  array must already be in the orientation, spacing and intensity range the
  bundle documents.

Bundles this has been run with:

| Bundle | Input | Result here |
|---|---|---|
| `endoscopic_tool_segmentation` (v0.6.2) | endoscope frame | runs on SurRoL renderings: marks the metallic wrist of the instrument, misses its black shaft |
| `spleen_ct_segmentation` | abdominal CT file | Dice 0.976 against the reference mask on a Decathlon spleen CT, 7 s on a CPU |

Other Zoo bundles with a segmentation or classification network should work
the same way; they have not been tried here. Bundles that are not a single
feed-forward network (detection, generation, the Zoo's own `vista3d`) need
more than this adapter does; for VISTA3D use [NV-Segment](#nv-segment).

## Using a vision model inside a simulator loop

A perception model can be attached to any simulator camera; its output
becomes part of the observation, so a policy (or a logger) sees it:

```python
env = surgkit.make("surrol/NeedlePick-v0")
env = surgkit.wrappers.PerceptionOverlay(env, tools, camera="scene")
obs, _ = env.reset(seed=0)
obs["images"]["scene.mask"]           # the tool mask, as an image
```

See [`examples/03_perception_on_simulator.py`](../examples/03_perception_on_simulator.py).
Models trained on clinical images are out of distribution on simulator
renderings; what they output there measures that gap as much as anything.

## What the numbers on this page are

Every figure above is one run on one scan or a handful of frames, on one
machine (an NVIDIA L4 with 24 GB, or its CPU). They show that the adapters
drive the models correctly and give an idea of cost. They are **not** an
evaluation of the models:

- The CT scans come from the Medical Segmentation Decathlon's spleen task,
  which is public training data; the segmentation models have very likely
  seen them. The Dice values are not held-out performance.
- One report from NV-Reason-CT was read for plausibility of form, not
  checked for clinical correctness.
- Three frames per video say nothing about variance.

A proper comparison needs a held-out set, enough cases for an interval, and
the reporting rules in [evaluation.md](evaluation.md).
