# SonoGym Data Preparation for GR00T-H

Generate GR00T-H-ready LeRobot v2.1 datasets from SonoGym's privileged expert controllers (`ExpertGuidance` for Task 1 Navigation, `ExpertSurgery` for Task 3 Surgery).

**Workload split:** AutoDL (RTX 4090 D) runs **only** the Isaac Sim physics & fixed-camera rendering rollout; **everything else** (filtering, H.264 video encoding, LeRobot v2.1 assembly, and GR00T-H normalization stats) runs on `hai` CPU nodes.

## Files

- `rollout_sim.py` — Runs on AutoDL (`sg6`, Isaac Sim 6.2 + IsaacLab 3.0). Collects 30 Hz fixed-view `tpv_camera` + EE-mounted `wrist_camera` MP4s + `.npz` (US frames, raw delta actions, 7D joint angles, 7D base-frame `eef_pose`, anatomical `gt_*` labels, terminal metrics).
- `build_lerobot_v2.py` — Runs on `hai` (`MAPS` env). Filters failed episodes, encodes H.264 `yuv420p` videos (`tpv_camera` + `wrist_camera` + `ultrasound`), writes LeRobot v2.1 parquet/meta files + `gt/` sidecar `.npz` files, and computes `meta/{stats,relative_stats,temporal_stats}.json`.
- `sonogym_guidance_config.py` / `sonogym_surgery_config.py` — GR00T-H `NEW_EMBODIMENT` modality configs (`REL_XYZ_ROT6D` via Copy-EEF, aligned with `TUM_SONATA_FRANKA`). Task 3 (`surgery`) additionally embeds SonoGym's 7D probe-to-drill relative pose (`task_state`).
- `run_hai_preprocess.sh` — Slurm CPU job script for `hai`.
- `check_pipeline.py` — Offline synthetic self-check verifying `build_lerobot_v2.py` + `LeRobotEpisodeLoader`.

## Dataset Storage Layout

All recorded datasets on `hai` live under `data_preprocessing/data/` (gitignored):

- `data_preprocessing/data/raw/<name>/` — Raw rollouts synced from AutoDL (`ep_*.npz`, `ep_*_tpv.mp4`, `ep_*_wrist.mp4`, `rollout_meta.json`).
- `data_preprocessing/data/lerobot/<name>/` — GR00T-H-ready LeRobot v2.1 datasets (`data/`, `videos/`, `gt/`, `meta/`).

| Dataset | Path | Raw → Kept Eps | Frames (30 Hz) | LeRobot Size | Videos | GT Sidecar Keys (`gt/`) | Slurm Jobs |
|---|---|---:|---:|---:|---|---|---|
| `guidance_mb_p5` (Task 1, MB, `P5`) | `data_preprocessing/data/lerobot/guidance_mb_p5/` | 1,500 → **1,500** (300×5) | 225,000 | 1.5 GB | `tpv_camera`, `wrist_camera`, `ultrasound` | `gt_seg_mask`, `gt_cur_cmd_pose`, `gt_goal_cmd_pose`, `gt_human_to_ee` | `192574`, `195209` |
| `surgery_mb_p5` (Task 3, MB, `P5`) | `data_preprocessing/data/lerobot/surgery_mb_p5/` | 1,680 → **1,500** (300×5) | 315,000 | 3.0 GB | `tpv_camera`, `wrist_camera`, `ultrasound` | `gt_seg_mask`, `gt_traj_state`, `gt_is_safe`, `gt_human_to_tip`, `gt_traj_geom` | `195088`, `195209` |
| `guidance_lb_p5` (Task 1, LB, `P5`, 4 Pix2Pix) | `data_preprocessing/data/lerobot/guidance_lb_p5/` | 1,500 → **1,500** (300×5) | 225,000 | 1.7 GB | `tpv_camera`, `wrist_camera`, `ultrasound` | `gt_seg_mask`, `gt_cur_cmd_pose`, `gt_goal_cmd_pose`, `gt_human_to_ee` | `193481`, `195209` |
| `surgery_lb_p5` (Task 3, LB, `P5`, 4 Pix2Pix) | `data_preprocessing/data/lerobot/surgery_lb_p5/` | 1,720 → **1,500** (300×5) | 315,000 | 2.7 GB | `tpv_camera`, `wrist_camera`, `ultrasound` | `gt_seg_mask`, `gt_traj_state`, `gt_is_safe`, `gt_human_to_tip`, `gt_traj_geom` | `195197`, `195209` |

### Download Prebuilt Datasets (`v0.3-datasets`)

All 4 verified LeRobot v2.1 datasets are hosted on GitHub Releases ([`v0.3-datasets`](https://github.com/AIGeeksGroup/SurgKit/releases/tag/v0.3-datasets); surgery archives are split into 1,500 MiB parts for GitHub's 2 GiB asset limit):

```bash
mkdir -p _dl_datasets data_preprocessing/data/lerobot
BASE=https://github.com/AIGeeksGroup/SurgKit/releases/download/v0.3-datasets
for f in \
    SHA256SUMS.txt \
    guidance_mb_p5.tar guidance_lb_p5.tar \
    surgery_mb_p5.tar.part00 surgery_mb_p5.tar.part01 \
    surgery_lb_p5.tar.part00 surgery_lb_p5.tar.part01; do
    curl -fL "$BASE/$f" -o "_dl_datasets/$f"
done
(cd _dl_datasets && sha256sum -c SHA256SUMS.txt)
tar -xf _dl_datasets/guidance_mb_p5.tar -C data_preprocessing/data/lerobot
tar -xf _dl_datasets/guidance_lb_p5.tar -C data_preprocessing/data/lerobot
cat _dl_datasets/surgery_mb_p5.tar.part* | tar -xf - -C data_preprocessing/data/lerobot
cat _dl_datasets/surgery_lb_p5.tar.part* | tar -xf - -C data_preprocessing/data/lerobot
rm -rf _dl_datasets
```

## Pipeline

### 1. Sync `rollout_sim.py` and Collect Raw Rollouts (AutoDL RTX)

```bash
# From hai: copy rollout script to AutoDL
scp -P 34444 data_preprocessing/rollout_sim.py root@connect.westb.seetacloud.com:/root/autodl-tmp/

# On AutoDL (RTX 4090 D):
cd /root/autodl-tmp && source .autodl/work/env6.sh

# Task 1: Ultrasound Navigation (MB, 5 training patients P5)
python rollout_sim.py \
    --task guidance --us conv --patients p5 \
    --num_episodes 1500 --num_envs 20 \
    --out /root/autodl-tmp/raw_rollouts/guidance_mb_p5

# Task 3: Ultrasound-Guided Surgery (MB, P5, 420 steps)
python rollout_sim.py \
    --task surgery --us conv --patients p5 \
    --num_episodes 1500 --num_envs 20 \
    --out /root/autodl-tmp/raw_rollouts/surgery_mb_p5
```

Key options: `--patients p5|p1|<comma-list>` (`p5` = `s0015,s0028,s0029,s0034,s0038` for training & IDT evaluation; `p1` = `s0010` held out for ODT cross-patient evaluation), `--us conv|net`, `--us_models <comma-list>`, `--record_stride 2` (60 Hz env → 30 Hz). Resume is automatic (existing `ep_*.npz` are skipped).

### 2. Transfer Raw Rollouts to `hai`

```bash
rsync -avP -e 'ssh -p 34444' \
    root@connect.westb.seetacloud.com:/root/autodl-tmp/raw_rollouts/guidance_mb_p5/ \
    data_preprocessing/data/raw/guidance_mb_p5/
```

### 3. Convert to GR00T-H LeRobot v2.1 & Compute Stats (`hai` Slurm CPU)

```bash
JID=$(sbatch --hold --parsable --exclude=haic-hgx-1 data_preprocessing/run_hai_preprocess.sh \
    data_preprocessing/data/raw/guidance_mb_p5 \
    data_preprocessing/data/lerobot/guidance_mb_p5)
mkdir -p "runs/$JID" && echo "Convert guidance_mb_p5 raw rollouts to GR00T-H LeRobot v2.1." > "runs/$JID/why.txt"
scontrol release "$JID"
```

Outputs a ready-to-train dataset under `data_preprocessing/data/lerobot/<name>/` (`data/`, `videos/`, `gt/`, `meta/{info,modality,stats,relative_stats,temporal_stats}.json`, `meta/{episodes,tasks}.jsonl`).
Note: GR00T-H trains on 30 Hz Copy-EEF (`action.eef_pose` from `observation.state[7:14]`); `action.delta_action` stores the instantaneous 60 Hz expert delta command. Keep `SONOGYM_ACTION_HORIZON` (default `16`) identical between preprocessing and fine-tuning.

### 4. Fine-Tune GR00T-H

Pass the converted dataset and task config directly to GR00T-H (`sonogym_guidance_config.py` for Task 1; `sonogym_surgery_config.py` for Task 3, with state dropout disabled so the 7D probe-to-drill `task_state` is kept):

```bash
python src/GR00T-H/gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-H-N1.7 \
    --dataset-path data_preprocessing/data/lerobot/surgery_mb_p5 \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path data_preprocessing/sonogym_surgery_config.py ...
```

Note on US brightness: `rollout_sim.py` applies a deterministic float32 gain before `uint8` quantization (`1.0` for `guidance/conv`, `6.0` for `guidance/net`, `4.0` for `surgery/conv`, `8.0` for `surgery/net`) and records `us_gain` in `rollout_meta.json`, which `build_lerobot_v2.py` propagates to `sonogym_us_gain` in `meta/info.json` so closed-loop evaluation applies the exact same scaling.

## Verified 5+5 Expert Sanity Check (`conv`, `s0010`, 30 Hz)

Verified end-to-end on AutoDL (RTX 4090 D, Isaac Sim 6.2 / IsaacLab 3.0) + `hai` CPU Slurm (`192444`, `192446`, `192448`, `192450`) before full-scale collection (temporary 5-episode directories deleted after verification):

| Task | Controller | Episodes (Kept) | Frames (30 Hz) | Terminal Metrics (min–max across 5 eps) | US Unique Levels (`sonogym_us_gain`) | GR00T-H Loader (`torchcodec`) |
|---|---|---|---|---|---|---|
| Task 1 (`guidance`) | `ExpertGuidance` (`xyzw` fix + `yaw_max=3.5` in `rollout_sim.py`) | 5 / 5 | 750 (150/ep) | `pos_err_mm`: `0.0083–0.0677`; `rot_err_deg`: `0.0007–0.0484`\* | `168–216` (`1.0`) | OK (`action.eef_pose` stats `(16, 3)`) |
| Task 3 (`surgery`) | `ExpertSurgery` | 5 / 5 | 1050 (210/ep) | `side_err_mm`: `0.021–0.056`; `insert_err_mm`: `0.0005–0.0035`; `rot_err_deg`: `0.73–1.10`; `safe_ratio`: `1.00` | `235–244` (`4.0`) | OK (`state.task_state` + `action.eef_pose` stats `(16, 3)`) |

\* `rollout_sim.py` patches upstream `robotic_US_guidance.yaml`'s `sim.patient_xz_range[1][2]` from `3.0` to `3.5 rad` at runtime (matching `patient_xz_init_range` and Task 3's `3.5 rad`, fixing the `3.0 < 3.14` target clamp without modifying AutoDL's SonoGym repo). Apply the same `3.5 rad` yaw cap during closed-loop evaluation of MAPS and all baselines.
