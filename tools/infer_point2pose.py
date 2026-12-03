"""Headless optimized Point2Pose -> masked object poses and HaWoR ICT29.

Run in a separate Point2Pose environment. Never installs packages, chooses an
occupied GPU, or adds outputs to training manifests.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ego_bridge.paths import models_dir, third_party_dir


def preflight(config, repo, weights):
    required = ['numpy', 'scipy', 'cv2', 'torch', 'omegaconf', 'open3d',
                'gtsam', 'sam2', 'tapnet', 'lightglue', 'numba', 'trimesh', 'skimage']
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    files = [weights / 'sam2.1_hiera_small.pt', weights / 'causal_bootstapir_checkpoint.pt']
    commit, dirty = None, False
    if (repo / '.git').exists():
        commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip())
    return dict(upstream_commit=commit, expected_commit=config['upstream_commit'],
                upstream_matches=commit == config['upstream_commit'] and not dirty,
                missing_packages=missing, missing_weights=[str(p) for p in files if not p.is_file()],
                package_check='presence only; runtime imports and compatibility not yet tested',
                network_inference_run=False, automatic_training_ingestion=False)


def idle_gpu(requested=None):
    """Reserve no resources on a GPU with an existing compute process."""
    listing = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                      '--format=csv,noheader'], text=True)
    occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid',
                                       '--format=csv,noheader'], text=True)
    busy = set(occupied.split())
    for line in listing.splitlines():
        index, uuid = [s.strip() for s in line.split(',')]
        if requested is not None and str(requested) != index:
            continue
        if uuid not in busy:
            return uuid
    raise RuntimeError('No idle GPU: Point2Pose was not started; existing GPU processes remain running')


def run_inference(a, selection, repo, weights):
    import cv2
    import numpy as np
    from ego_bridge.point2pose_frontend import (
        load_rgbd_manifest, select_interaction_mask, compose_object_poses, object_context_ict29)
    from ego_bridge.hawor_frontend import convert_hand

    manifest = load_rgbd_manifest(a.rgbd_manifest, a.video)
    times, K = manifest['timestamps_s'], manifest['intrinsics']
    cameras = manifest['camera_to_reference']
    if a.static_camera and cameras is not None:
        raise ValueError('Choose camera poses in the manifest OR --static-camera')
    if cameras is None and not a.static_camera:
        raise ValueError('ICT29 export needs camera poses in the manifest or --static-camera')
    # Use the identical first-camera reference as the HaWoR adapter.
    if cameras is not None:
        cameras = np.linalg.inv(cameras[0])[None] @ cameras
    hand_receipt = json.loads(a.hands.with_name('receipt.json').read_text(encoding='utf-8'))
    if hand_receipt.get('video_sha256') != manifest['metadata']['rgb_video_sha256']:
        raise ValueError('Hand predictions belong to another RGB video')
    if hand_receipt.get('method') != 'hawor':
        raise ValueError('Expected HaWoR hand predictions')
    hands = np.load(a.hands, allow_pickle=False)
    if len(hands['timestamps_s']) != len(times) or not np.allclose(hands['timestamps_s'], times, atol=1e-6, rtol=0):
        raise ValueError('HaWoR and RGB-D timestamps must align, without resampling before tracking')
    if not np.allclose(hands['intrinsics'], K, atol=1e-6, rtol=0):
        raise ValueError('HaWoR and P2P must use the same calibrated RGB intrinsics')
    observed = hands['valid'].copy() & (hands['detector_scores'] > 0)
    if not observed[0].any():
        raise ValueError('First frame lacks an observed hand; automatic target initialization cannot proceed')
    stats = json.loads(a.normalization.read_text(encoding='utf-8'))
    stats = stats.get('normalization', stats)
    for key in ('mean', 'std'):
        value = np.asarray(stats[key], float)
        if value.shape != (3,) or not np.isfinite(value).all() or (key == 'std' and np.any(value <= 0)):
            raise ValueError('Use the finite shared 3D position normalization with positive std')
    a.output.mkdir(parents=True, exist_ok=True)
    if any((a.output / x).exists() for x in ('object_pose_native.npz', 'human_context_ict29_20hz.npz')):
        raise FileExistsError('Use a fresh output directory to preserve previous extraction results')

    # Set device visibility before importing either torch or upstream SAM2.
    os.environ['CUDA_VISIBLE_DEVICES'] = idle_gpu(a.gpu)
    import torch
    from omegaconf import OmegaConf
    sys.path.insert(0, str(repo))
    from point2pose.pipeline.modular_pipeline import ModularPipeline
    from point2pose.data_types.frame import Frame
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    cfg = OmegaConf.load(repo / selection['upstream_profile'])
    cfg.segmenter.params.checkpoint = str(weights / 'sam2.1_hiera_small.pt')
    cfg.tracker.params.checkpoint_path = str(weights / 'causal_bootstapir_checkpoint.pt')
    # Patch paths only; retain the pinned upstream optimized architecture/settings.
    for name in ('pipeline', 'sampler', 'criterion', 'visualization'):
        for key in list(cfg[name].params):
            if key.endswith('_dir') or key.endswith('_save_path'):
                cfg[name].params[key] = str(a.output / 'upstream' / name / key)
    cfg.pipeline.params.save_pose = False  # Our export records real video timestamps.
    OmegaConf.save(cfg, a.output / 'effective_config.yaml')
    torch.manual_seed(0)
    pipeline = ModularPipeline(cfg)
    generator = SAM2AutomaticMaskGenerator(pipeline.frontend.segmenter.predictor,
                                          points_per_side=16, points_per_batch=32)
    cap = cv2.VideoCapture(str(a.video))
    motions, lost, residuals, latency = [], [], [], []
    initial = None
    initialization = None
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for i, (timestamp, depth_path) in enumerate(zip(times, manifest['depth_files'])):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f'RGB video ends before depth frame {i}')
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                depth = (np.load(depth_path, allow_pickle=False) if depth_path.suffix == '.npy'
                         else cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED))
                if depth is None or depth.shape != rgb.shape[:2] or depth.ndim != 2:
                    raise ValueError(f'Depth frame {i} is not aligned to RGB resolution')
                depth = np.asarray(depth, np.float32)
                depth[~np.isfinite(depth) | (depth <= 0)] = 0
                if not np.any(depth):
                    raise ValueError(f'Depth frame {i} has no valid measurements')
                mask = None
                if i == 0:
                    candidates = generator.generate(rgb)
                    mask, initialization = select_interaction_mask(candidates, hands['joints_camera'][0], observed[0], K)
                    cv2.imwrite(str(a.output / 'initial_object_mask.png'), mask.astype(np.uint8) * 255)
                    mask = torch.from_numpy(mask[None, None]).to('cuda')
                    del generator, candidates
                frame = Frame(id=i, rgb=rgb, depth=depth, mask=mask, intrinsics=K,
                              depth_factor=manifest['depth_units_per_meter'], timestamp=float(timestamp))
                torch.cuda.synchronize()
                tick = time.perf_counter()
                pipeline.step(frame)
                torch.cuda.synchronize()
                latency.append(time.perf_counter() - tick)
                if len(pipeline.objects) != 1:
                    raise RuntimeError('This automatic initializer expects exactly one tracked interaction object')
                if initial is None:
                    initial = np.stack([obj.init_pose.copy() for obj in pipeline.objects])
                motions.append(np.stack([obj.pose.copy() for obj in pipeline.objects]))
                lost.append([obj.lost for obj in pipeline.objects])
                residuals.append([float(obj.mean_residual) for obj in pipeline.objects])
            if cap.read()[0]:
                raise ValueError('RGB video has more frames than the RGB-D manifest')
    finally:
        cap.release()
        for handle in pipeline.pose_log_files:
            if handle is not None:
                handle.close()
    tracking_seconds = time.perf_counter() - started
    poses, valid = compose_object_poses(motions, initial, lost)
    np.savez_compressed(a.output / 'object_pose_native.npz', timestamps_s=times,
                        object_pose_camera=poses, object_valid=valid, initial_object_pose=initial,
                        motion_from_initial_camera=motions, lost=lost, residual_m=residuals,
                        intrinsics=K, pipeline_seconds=latency)
    hand_cfg = json.loads((ROOT / 'configs/human_demo_frontend.json').read_text(encoding='utf-8'))
    geom = [convert_hand(hands['joints_camera'][:, j], observed[:, j], times,
                         camera_to_world=cameras, static_camera=a.static_camera,
                         target_fps=selection['output_fps'], close_m=hand_cfg['close_distance_m'],
                         open_m=hand_cfg['open_distance_m']) for j in range(2)]
    context = object_context_ict29(poses, valid, times,
        np.stack([g['hand_pose_reference'] for g in geom], 1),
        np.stack([g['geometry_valid'] for g in geom], 1),
        np.stack([g['grasp_proxy'] for g in geom], 1), geom[0]['timestamps_s'],
        mean=stats['mean'], std=stats['std'], camera_to_reference=cameras, static_camera=a.static_camera)
    np.savez_compressed(a.output / 'human_context_ict29_20hz.npz', **context)
    report = dict(backend='point2pose', upstream_commit=selection['upstream_commit'],
        profile=selection['upstream_profile'], input_video_sha256=manifest['metadata']['rgb_video_sha256'],
        input_manifest_sha256=hashlib.sha256(a.rgbd_manifest.read_bytes()).hexdigest(),
        network_inference_run=True, frames=len(times), valid_object_frames=int(valid.sum()),
        initialization=initialization, depth_source=manifest['metadata']['depth_source'],
        depth_units_per_meter=manifest['depth_units_per_meter'],
        pose_convention=selection['pose_convention'], object_axis_convention=selection['object_axis_convention'],
        mean_pipeline_ms_excluding_first=float(np.mean(latency[1:]) * 1000),
        tracking_seconds_including_decode_and_auto_initialization=tracking_seconds,
        estimated_hand_metric_scale_not_calibrated=True, accuracy_against_ground_truth_verified=False,
        normalization={k:stats[k] for k in ('mean', 'std')}, automatic_training_ingestion=False)
    (a.output / 'receipt.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/object_frontend_point2pose.json')
    p.add_argument('--repo', type=Path, default=third_party_dir() / 'point-to-pose',
                   help='Point2Pose checkout at the pinned commit (default: $EGO_THIRD_PARTY_DIR/point-to-pose)')
    p.add_argument('--weights', type=Path, default=models_dir() / 'point2pose',
                   help='SAM2.1-small and causal BootsTAPIR checkpoints (default: $EGO_MODELS_DIR/point2pose)')
    p.add_argument('--preflight', action='store_true', help='Check environment; does not load networks or allocate GPU memory')
    p.add_argument('--video', type=Path)
    p.add_argument('--rgbd-manifest', type=Path)
    p.add_argument('--hands', type=Path, help='HaWoR predictions.npz and adjacent receipt.json')
    p.add_argument('--normalization', type=Path)
    p.add_argument('--static-camera', action='store_true')
    p.add_argument('--gpu', type=int, help='Only use this GPU if it has no compute processes')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    for name in ('repo', 'weights', 'output', 'video', 'rgbd_manifest', 'hands', 'normalization'):
        value = getattr(a, name)
        if value is not None:
            setattr(a, name, value.resolve())
    selection = json.loads(a.config.read_text(encoding='utf-8'))
    check = preflight(selection, a.repo, a.weights)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'preflight.json').write_text(json.dumps(check, indent=2), encoding='utf-8')
    if a.preflight:
        print(json.dumps(check, indent=2))
        return
    if not all(getattr(a, k) is not None for k in ('video', 'rgbd_manifest', 'hands', 'normalization')):
        p.error('Inference requires --video, --rgbd-manifest, --hands and --normalization')
    if check['missing_packages'] or check['missing_weights'] or not check['upstream_matches']:
        p.error('Point2Pose environment is not ready; see preflight.json')
    run_inference(a, selection, a.repo, a.weights)


if __name__ == '__main__':
    main()
