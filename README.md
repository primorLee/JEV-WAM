<p align="center">
  <img src="assets/jevwam_logo.png" height="100" alt="JEV-WAM">
</p>

<h2 align="center">JEV-WAM: In-Context Learning from Human Ego Demonstrations</h2>

<p align="center">
  Wenzhen Li<sup>1,2,*</sup> · Weitao Ma<sup>3,*</sup> · Chenxu Zhang<sup>4,*</sup> · Xiaofang Wu<sup>5,*</sup> · Haojian Huang<sup>6,7,*</sup> · Yunlong Jia<sup>8,*</sup> ·
  Qiang Huang<sup>9</sup> · Qichao Zhao<sup>10</sup> · Yixing Song<sup>6</sup> · Lei Zhang<sup>11,†</sup> · Heng Cao<sup>12,†</sup> · Qunyou Liu<sup>13,†</sup> ·
  Dongfu Yin<sup>14</sup> · Haoye Dong<sup>15</sup> · Shengran Guo<sup>16</sup> · Wei Zhai<sup>9</sup> · Chenpeng Wang<sup>17</sup> · Yuhu Shan<sup>2,†</sup>
</p>

<p align="center">
  <sup>1</sup>University of Macau · <sup>2</sup>BYBOT Robotics · <sup>3</sup>City University of Hong Kong (Dongguan) · <sup>4</sup>Imperial College London ·
  <sup>5</sup>Hunan University · <sup>6</sup>The University of Hong Kong · <sup>7</sup>The Hong Kong University of Science and Technology (Guangzhou) · <sup>8</sup>University of Southern California · <sup>9</sup>Fudan University ·
  <sup>10</sup>Tsinghua University · <sup>11</sup>X Star Technology · <sup>12</sup>Microsoft · <sup>13</sup>Veloxis AI ·
  <sup>14</sup>Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ) · <sup>15</sup>Sun Yat-sen University ·
  <sup>16</sup>North Carolina State University · <sup>17</sup>Yixin
  <br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author · Project lead: Yuhu Shan
</p>

<p align="center">
  <a href="https://primorlee.github.io/JEV-WAM/"><b>Project Page</b></a> ·
  <b>arXiv</b> (coming soon) ·
  <a href="https://huggingface.co/wenqqqq/JEV-WAM"><b>Weights</b></a> ·
  <a href="https://huggingface.co/datasets/wenqqqq/JEV-WAM"><b>Data</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Overview of JEV-WAM">
</p>

From one bare-hand video, a robot with fixed weights performs the demonstrated task in its own scene.
**JEV-WAM** encodes hand and robot demonstrations in one action space, **EGO** (an event-adaptive sequence of
virtual-gripper poses and openings), so in-context imitation is learned from robot trajectory pairs alone.
**JEV**, a vision-language model aligned with EGO, selects the segment to imitate next, and a **world action model**
executes it. On RoboTwin 2.0, JEV-WAM reaches 63.1% success in unseen scenes and 36.4% on held-out tasks; on a real
robot it follows bare-hand videos zero-shot, retaining 90% of its robot-demonstration success.

## Release plan

- [x] Project page
- [ ] arXiv paper
- [x] EGO representation and JEV segment selector code (partial release, this repository)
- [ ] World action model, action expert and evaluation code
- [ ] Model weights
- [ ] Data

This is a partial code release: it covers the EGO demonstration representation (for robot and human-hand
demonstrations) and the JEV segment selector. The world action model, the action expert and the RoboTwin
evaluation will be released later (see [Not included yet](#not-included-yet)).

## Method overview

JEV-WAM imitates a new demonstration in context, with fixed model parameters.
Human-hand videos and robot trajectories are both encoded as **EGO**: an
event-adaptive sequence of virtual-gripper poses and openings, split into
segments at grasps and releases. **JEV**, a Qwen3.5 vision-language model with a
LoRA adapter and an EGO encoder aligned to its visual features, looks at the
robot's current camera views and chooses which demonstration segment to imitate
next. It does this again at every step of the closed loop. A **world action
model** (Wan2.2 5B with a ControlNet-style control branch and an action expert)
takes the chosen EGO segment as its condition. It predicts future frames and an
action chunk for the current scene. Training uses only pairs of independent
robot trajectories from RoboTwin 2.0: a demonstration A and a query episode B
of the same task. At test time a human or robot demonstration can be swapped in
without retraining.

## How the files map to the method

| Method component | Files |
|---|---|
| **EGO action space.** Per arm or hand, one ICT29 token per retained time step: entity ID, own pose (xyz + 6D rotation), pose relative to the left and right grippers, gripper closure | `src/ego_bridge/schema.py`, `skeleton_data.py`, `ict_context.py`, `robotwin_data.py` (URDF forward kinematics, ICT29 context) |
| **Event-adaptive sampling.** Mandatory anchors at gripper opening/closing; denser samples around events; original timestamps kept | `src/ego_bridge/event_context.py` |
| **Segmentation at grasps/releases.** Candidate segments end where each continuous gripper change ends; nothing is dropped | `src/ego_bridge/jev.py` (`segment_demonstration`), `segment_conditioning.py` (content-bound segments `BoundSegment`) |
| **Robot demonstrations (RoboTwin 2.0)** | `tools/download_robotwin_lerobot.py`, `tools/build_robotwin_bimanual.py`, `src/ego_bridge/robotwin_tasks.py`, `task_partitions.py`, `configs/robotwin_task_splits.json` |
| **Human-hand demonstrations.** A virtual gripper from wrist, thumb and index keypoints; TCP at the fingertip midpoint; opening = fingertip distance with a hysteresis pinch proxy | `src/ego_bridge/hawor_frontend.py`, `reviv_frontend.py`; `tools/run_hand_frontend.py` (HaWoR), `tools/convert_hawor_hand.py`, `tools/run_reviv.py`, `tools/convert_reviv_hand.py`, `tools/extract_human_demo.py`, `configs/human_demo_frontend.json` |
| **Object poses for human videos (optional)** | Point2Pose on RGB-D: `src/ego_bridge/point2pose_frontend.py`, `tools/infer_point2pose.py`, `configs/object_frontend_point2pose.json`. RGB-only: `src/ego_bridge/object_frontend.py`, `tools/infer_object_frontend.py`, `tools/track_objects_cotracker.py`, `tools/complete_hawor_objects.py` |
| **JEV stage 1: EGO encoder alignment.** A temporal Transformer over complete EGO segments, aligned at exact keyframe times to frozen Qwen3.5 vision features of three synchronized views (cosine + contrastive + reconstruction) | `tools/build_jev_alignment_data.py`, `experiments/jev_alignment/ego_encoder.py`, `train_alignment.py`, `preflight.py`, `alignment_config.json`, `base_manifest.json` |
| **JEV stage 2: next-segment selector.** Qwen3.5-4B with a fresh language-only LoRA. Inputs: task text, current three-view B images, candidate segments from the target demonstration and two other-task demonstrations. EGO tokens replace placeholder tokens. Output: one candidate ID. Trained with an accepted-set loss on automatic pseudo-labels (event-sequence + motion DTW between A and B) | `src/ego_bridge/jev_stage_supervision.py`, `segment_conditioning.py`, `jev_full_ego.py`, `training_runtime.py`; `tools/build_jev_stage_windows.py`, `build_jev_choices.py`, `expand_jev_validation.py`, `train_jev_full_ego.py`, `select_jev_full_ego.py`, `report_jev_selection.py`; `configs/jev_selector.json` |
| Paths and environment variables | `src/ego_bridge/paths.py` |
| Unit tests | `tests/`, `experiments/jev_alignment/test_ego_encoder.py` |

## Installation

The code targets **Linux** (it uses `fcntl` file locks and NCCL), Python 3.10 and
CUDA GPUs for JEV training. EGO preprocessing runs on CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests experiments/jev_alignment/test_ego_encoder.py
```

The tools add `src/` to `sys.path` themselves. To import the package elsewhere,
set `PYTHONPATH=src`.

If `peft` fails to import because of an incompatible optional `torchao`
installation, uninstall `torchao`. The LoRA used here does not need it.

## Paths and environment variables

No path points to a specific machine. Every location is a command-line argument
or one of these variables (defaults are inside the checkout):

| Variable | Meaning | Default |
|---|---|---|
| `EGO_DATA_ROOT` | raw datasets | `<repo>/data` |
| `EGO_OUTPUT_ROOT` | generated datasets, runs, reports | `<repo>/output` |
| `EGO_MODELS_DIR` | downloaded weights | `<repo>/models` |
| `EGO_THIRD_PARTY_DIR` | upstream source checkouts | `<repo>/third_party` |
| `QWEN_MODEL_DIR` | local `Qwen/Qwen3.5-4B` snapshot | `$EGO_MODELS_DIR/Qwen3.5-4B` |
| `ROBOTWIN_ASSETS_DIR` | RoboTwin `embodiments/aloha-agilex` (URDF + `config.yml`) | `$EGO_THIRD_PARTY_DIR/RoboTwin_assets/embodiments/aloha-agilex` |
| `HF_ENDPOINT` | Hugging Face Hub endpoint or mirror (dataset download) | `https://huggingface.co` |

JSON configs (for example `configs/jev_selector.json`) may use `${VAR}`
placeholders. Relative config paths are resolved against the repository root.

## External assets and environments

| Asset | Where it goes | Notes |
|---|---|---|
| `Qwen/Qwen3.5-4B` | `$QWEN_MODEL_DIR` | Check the files against `experiments/jev_alignment/base_manifest.json` |
| RoboTwin 2.0 LeRobot dataset `lerobot/robotwin_unified` @ `1287871839fae2296bc27b88a5457c3e1eba8e1f` | `$EGO_DATA_ROOT/robotwin_lerobot_v3` | Downloaded and verified by `tools/download_robotwin_lerobot.py` |
| RoboTwin `aloha-agilex` embodiment assets | `$ROBOTWIN_ASSETS_DIR` | `--round-task-holdout` builds check the URDF SHA-256 in `robotwin_tasks.py` |
| HaWoR checkout + weights, WiLoR detector, MANO | `$EGO_THIRD_PARTY_DIR/HaWoR`, `$EGO_MODELS_DIR/hand_frontends` (layout in `tools/run_hand_frontend.py`) | Use HaWoR's own environment (`--hand-python`). **MANO must be obtained separately under the MANO license.** HaWoR/WiLoR are CC BY-NC-ND 4.0 |
| ReViV checkout, `reviv_500b` weights, Cosmos DV4x8x8 tokenizer | `$EGO_THIRD_PARTY_DIR/reviv4d`, `$EGO_MODELS_DIR/reviv_500b`, `$EGO_MODELS_DIR/reviv_cosmos_dv4x8x8` | ReViV's own environment. Weights are non-commercial (`LICENSE_WEIGHTS`) |
| Point2Pose checkout, `sam2.1_hiera_small.pt`, PyTorch `causal_bootstapir_checkpoint.pt` | `$EGO_THIRD_PARTY_DIR/point-to-pose`, `$EGO_MODELS_DIR/point2pose` | Point2Pose's own environment (`--p2p-python`). Needs calibrated, aligned RGB-D (`p2p-rgbd-v1` manifest; see `src/ego_bridge/point2pose_frontend.py`) |
| RGB-only object pipeline: Grounding DINO tiny, SAM ViT-B, Depth Anything V2 metric Hypersim small, Orient Anything V2, CoTracker3 | `$EGO_MODELS_DIR/object_frontend/...`, `$EGO_THIRD_PARTY_DIR/{Depth-Anything-V2,Orient-Anything-V2,co-tracker}` | CoTracker3 is CC BY-NC 4.0 |

Licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Usage

### 1. Robot EGO data (RoboTwin 2.0)

```bash
# Inventory of the pinned revision + resumable, hash-verified download
python tools/download_robotwin_lerobot.py
# 20 Hz bimanual TCP poses + gripper closure for all episodes, independent A/B pairs,
# held-out tasks (src/ego_bridge/task_partitions.py) excluded from training
python tools/build_robotwin_bimanual.py --round-task-holdout --workers 16
# -> $EGO_OUTPUT_ROOT/datasets/robotwin_bimanual/{manifest.json, geometry/*.npz, heldout_exclusion.json}
```

### 2. Human-hand EGO data

```bash
# HaWoR hands -> per-hand 20 Hz virtual-gripper geometry (hands only)
python tools/extract_human_demo.py --video demo.mp4 --output out/demo \
    --hand-python /path/to/hawor-env/bin/python [--intrinsics K.npy]

# Hands + object poses with Point2Pose (calibrated RGB-D) to export full ICT29
python tools/extract_human_demo.py --video demo.mp4 --output out/demo_objects \
    --hand-python /path/to/hawor-env/bin/python --p2p-python /path/to/p2p-env/bin/python \
    --rgbd-manifest rgbd.json --static-camera \
    --normalization $EGO_OUTPUT_ROOT/datasets/robotwin_bimanual/manifest.json

# Alternative hand frontend: ReViV
python tools/run_reviv.py --video demo.mp4 --output-dir out/reviv --python /path/to/reviv-env/bin/python
python tools/convert_reviv_hand.py --joints out/reviv/demo_tok_rhand.npy --side right \
    --camera9 out/reviv/demo_tok_cam.npy --output out/reviv/right_gripper20hz.npz
```

Hand outputs are monocular metric estimates in the first camera frame, not
calibrated measurements. The pinch flag is a hysteresis proxy on fingertip
distance (thresholds in `configs/human_demo_frontend.json`). Frames that are
missing or degenerate stay masked and are never interpolated.

### 3. JEV stage 1: EGO encoder alignment

```bash
MANIFEST=$EGO_OUTPUT_ROOT/datasets/robotwin_bimanual/manifest.json
RUN=$EGO_OUTPUT_ROOT/jev_alignment
python tools/build_jev_alignment_data.py --manifest $MANIFEST --run-root $RUN
python tools/build_jev_alignment_data.py --run-root $RUN --materialize-images
torchrun --nproc_per_node=2 experiments/jev_alignment/preflight.py --run-root $RUN
torchrun --nproc_per_node=2 experiments/jev_alignment/train_alignment.py \
    --config experiments/jev_alignment/alignment_config.json --run-root $RUN
# -> $RUN/training/alignment/weights-*.pt; best_alignment.json names the selected step
```

### 4. JEV stage 2: next-segment selector

```bash
CHOICES=$EGO_OUTPUT_ROOT/jev_choices
python tools/build_jev_stage_windows.py --manifest $MANIFEST --output $EGO_OUTPUT_ROOT/jev_windows/windows.jsonl
python tools/build_jev_choices.py --manifest $MANIFEST --stage-windows $EGO_OUTPUT_ROOT/jev_windows/windows.jsonl \
    --alignment-data $RUN/alignment_data --output $CHOICES
python tools/build_jev_alignment_data.py --run-root $CHOICES --materialize-images   # current-B images
# Optional: denser fixed held-out validation set (required by "full_validation": true)
python tools/expand_jev_validation.py --manifest $MANIFEST --windows $EGO_OUTPUT_ROOT/jev_windows/windows.jsonl \
    --original-choices $CHOICES --alignment-data $RUN/alignment_data --output $EGO_OUTPUT_ROOT/jev_choices_expanded

# Set "alignment_checkpoint" (and "dataset"/"image_root" if you expanded validation) in configs/jev_selector.json, then:
torchrun --nproc_per_node=8 tools/train_jev_full_ego.py --config configs/jev_selector.json --train \
    --preflight --preflight-output $EGO_OUTPUT_ROOT/jev_selector_preflight
torchrun --nproc_per_node=8 tools/train_jev_full_ego.py --config configs/jev_selector.json --train
python tools/report_jev_selection.py --output $EGO_OUTPUT_ROOT/jev_selector

# Inference: choose the next segment for one record (same schema as training, labels ignored)
python tools/select_jev_full_ego.py --config configs/jev_selector.json \
    --checkpoint $EGO_OUTPUT_ROOT/jev_selector/weights-XXXXXX.pt \
    --record record.json --image-root $CHOICES/images_dataset --output choice.json
```

The selector output is a content-bound A interval (episode, geometry hash,
start/end frame). The world action model consumes it through
`segment_conditioning.encode_bound`.

## Not included yet

These parts are planned for a later release:

- the world action model (Wan2.2-TI2V-5B with a control branch and LoRA) and the
  action expert, with their training on independent A/B pairs;
- closed-loop RoboTwin 2.0 evaluation (unseen scenes, held-out tasks,
  target-varying demonstrations, cross-arm settings) and real-robot deployment;
- model checkpoints and processed datasets.

## Citation

```bibtex
@article{li2026jevwam,
  title   = {JEV-WAM: In-Context Learning from Human Ego Demonstrations},
  author  = {Li, Wenzhen and Ma, Weitao and Zhang, Chenxu and Wu, Xiaofang
             and Huang, Haojian and Jia, Yunlong and Huang, Qiang and Zhao, Qichao
             and Song, Yixing and Zhang, Lei and Cao, Heng and Liu, Qunyou
             and Yin, Dongfu and Dong, Haoye and Guo, Shengran and Zhai, Wei
             and Wang, Chenpeng and Shan, Yuhu},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). The upstream models, code and data
that the tools call are not included and keep their own licenses, several of them non-commercial (HaWoR, WiLoR, MANO,
the ReViV weights, CoTracker3); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
