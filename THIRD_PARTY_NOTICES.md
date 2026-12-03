# Third-party notices

This release contains no copied upstream source files, so there are no upstream
file headers to keep. The project code follows conventions of, or calls, the
projects below. Upstream code, weights and data are downloaded separately, and
their own licenses apply to them.

## Conventions followed by project code

| Upstream | Pinned revision | License (as published upstream) | Where it matters here |
|---|---|---|---|
| [HumanEgo](https://github.com/TX-Leo/HumanEgo) | `e61751ef36cc6c9077145debdb14d45e53f25768` | PolyForm Noncommercial 1.0.0 | `src/ego_bridge/schema.py` re-implements HumanEgo's ICT token layout and its 6D rotation packing (float32 Gram-Schmidt, interleaved columns) so that values match. `src/ego_bridge/object_frontend.py` uses HumanEgo's object-orientation convention `R = Rz(roll) @ Rx(elevation) @ Ry(azimuth)`. No HumanEgo source file is included. |

## Upstream code and models called by the tools

None of these are bundled. Each runs from its own checkout and environment.

| Upstream | Pinned revision | Code license | Used by |
|---|---|---|---|
| [HaWoR](https://github.com/ThunderVVV/HaWoR) | code `66c7d4108d58a716deccd192cb7645170cdc7bd7`, weights `da6335f47f9806308992d5ae1002a4cc5f7252c2` | CC BY-NC-ND 4.0 | `tools/run_hand_frontend.py`, `tools/extract_human_demo.py` |
| [WiLoR](https://github.com/rolpotamias/WiLoR) (hand detector used by HaWoR) | as distributed with the HaWoR setup | CC BY-NC-ND 4.0 | `tools/run_hand_frontend.py` |
| [MANO](https://mano.is.tue.mpg.de/) hand model | - | MANO license (registration required; non-commercial research) | required by HaWoR/WiLoR |
| [ReViV](https://github.com/lvsean/reviv4d) | `9542b51c1bc948eab7e08938bcbea7d17a24e251` | Apache-2.0 (code); released weights under the upstream `LICENSE_WEIGHTS` (non-commercial research) | `tools/run_reviv.py`, `src/ego_bridge/reviv_frontend.py` |
| NVIDIA Cosmos tokenizer (DV4x8x8, used by ReViV) | as required by ReViV | NVIDIA model license | `tools/run_reviv.py` |
| [Point2Pose](https://github.com/tzuyuan/point-to-pose) | `51856226610df75e5c06e8de545bd27f7c4ba99c` | BSD-3-Clause | `tools/infer_point2pose.py`, `src/ego_bridge/point2pose_frontend.py` |
| [SAM 2](https://github.com/facebookresearch/sam2) (SAM2.1 small) | as required by Point2Pose | Apache-2.0 | `tools/infer_point2pose.py` |
| [TAPNet / BootsTAPIR](https://github.com/google-deepmind/tapnet) (causal PyTorch checkpoint) | as required by Point2Pose | Apache-2.0 | `tools/infer_point2pose.py` |
| [CoTracker3](https://github.com/facebookresearch/co-tracker) | `scaled_offline` checkpoint | CC BY-NC 4.0 | `tools/track_objects_cotracker.py` |
| [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) (tiny, via `transformers`) | - | Apache-2.0 | `tools/infer_object_frontend.py` |
| [Segment Anything](https://github.com/facebookresearch/segment-anything) (ViT-B, via `transformers`) | - | Apache-2.0 | `tools/infer_object_frontend.py` |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (metric Hypersim small) | - | Apache-2.0 (code); check the license of the chosen checkpoint | `tools/infer_object_frontend.py` |
| [Orient Anything V2](https://github.com/SpatialVision/Orient-Anything-V2) | - | CC BY 4.0 | `tools/infer_object_frontend.py` |
| [VGGT](https://github.com/facebookresearch/vggt) (dependency of Orient Anything V2) | - | VGGT License v1 | `tools/infer_object_frontend.py` |
| Qwen3.5-4B (`Qwen/Qwen3.5-4B`) | file hashes in `experiments/jev_alignment/base_manifest.json` | see the `LICENSE` file shipped with the model | JEV stage 1 and stage 2 |

## Data

| Dataset | Pinned revision | Used by |
|---|---|---|
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) LeRobot export `lerobot/robotwin_unified` | `1287871839fae2296bc27b88a5457c3e1eba8e1f` | `tools/download_robotwin_lerobot.py`, `tools/build_robotwin_bimanual.py` |
| RoboTwin `aloha-agilex` embodiment assets (URDF, `config.yml`) | URDF SHA-256 in `src/ego_bridge/robotwin_tasks.py` | `src/ego_bridge/robotwin_data.py` (forward kinematics) |

RoboTwin code is MIT-licensed. Check the dataset card for the dataset's terms.

The licenses above were read from each upstream repository's published
license file. Check them again before redistribution.
