"""Adapters for the pinned official Point2Pose implementation.

No predicted depth fallback, object-name list, or invented pose on track loss.
The automatic target selector is a task-local heuristic, not a P2P contribution.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from .schema import build_ict, validate_pose
from .object_frontend import resample_poses


def load_rgbd_manifest(path, video=None):
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema') != 'p2p-rgbd-v1':
        raise ValueError('Expected manifest schema p2p-rgbd-v1')
    if data.get('depth_source') not in ('sensor', 'calibrated_stereo', 'simulator'):
        raise ValueError('P2P profile requires sensor, calibrated stereo or simulator depth')
    if data.get('depth_aligned_to_rgb') is not True or data.get('intrinsics_calibrated') is not True:
        raise ValueError('Aligned depth and calibrated RGB intrinsics are required')
    K = np.asarray(data['intrinsics'], dtype=float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('Invalid calibrated intrinsics')
    if not np.allclose(K[2], [0, 0, 1]):
        raise ValueError('Intrinsics must use the optical camera convention')
    times = np.asarray(data['timestamps_s'], dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('At least two strictly increasing RGB-D timestamps are required')
    factor = float(data['depth_units_per_meter'])
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Explicit positive depth_units_per_meter is required')
    files = [(path.parent / p).resolve() for p in data['depth_files']]
    if len(files) != len(times) or not all(p.is_file() for p in files):
        raise ValueError('One existing depth file per RGB timestamp is required')
    if video is not None:
        digest = hashlib.sha256(Path(video).read_bytes()).hexdigest()
        if data.get('rgb_video_sha256') != digest:
            raise ValueError('RGB-D manifest does not identify this RGB video')
    cameras = None
    if 'camera_to_reference' in data:
        cameras = np.asarray(data['camera_to_reference'], dtype=float)
        if cameras.shape != (len(times), 4, 4):
            raise ValueError('Camera transforms must align with RGB-D frames')
        for camera in cameras:
            validate_pose(camera)
    return dict(metadata=data, timestamps_s=times, intrinsics=K,
                depth_files=files, depth_units_per_meter=factor,
                camera_to_reference=cameras)


def compose_object_poses(motion, initial_pose, lost):
    """Upstream Object.pose is motion, NOT the object's camera-space pose."""
    motion = np.asarray(motion, dtype=float)
    initial = np.asarray(initial_pose, dtype=float)
    lost = np.asarray(lost, dtype=bool)
    if motion.ndim != 4 or motion.shape[2:] != (4, 4):
        raise ValueError('Expected motion [T,N,4,4]')
    if initial.shape != motion.shape[1:] or lost.shape != motion.shape[:2]:
        raise ValueError('Initial poses or lost flags do not match objects')
    for pose in initial:
        validate_pose(pose)
    result = np.full_like(motion, np.nan)
    valid = ~lost & np.isfinite(motion).all((2, 3))
    for t, n in np.argwhere(valid):
        try:
            result[t, n] = validate_pose(motion[t, n]) @ initial[n]
        except ValueError:
            valid[t, n] = False
    return result, valid


def select_interaction_mask(candidates, joints_camera, hand_valid, intrinsics):
    """Select one automatic SAM candidate near a hand, without semantic labels.

    Reject masks covering multiple hand joints. Failure is explicit; no forced
    largest-object selection when the evidence does not support a target.
    """
    import cv2
    joints = np.asarray(joints_camera, dtype=float)
    valid = np.asarray(hand_valid, dtype=bool)
    if joints.shape != (2, 21, 3) or valid.shape != (2,):
        raise ValueError('Expected two HaWoR hands in camera coordinates')
    hands = joints[valid & np.isfinite(joints).all((1, 2)) & (joints[..., 2] > 0).all(1)]
    if not len(hands):
        raise ValueError('No observed hand available for automatic target selection')
    q = hands @ np.asarray(intrinsics).T
    uv = q[..., :2] / q[..., 2:3]
    ranked = []
    for i, candidate in enumerate(candidates):
        mask = np.asarray(candidate['segmentation'], dtype=bool)
        h, w = mask.shape
        if not 64 <= mask.sum() <= .5 * h * w:
            continue
        xy = np.rint(uv.reshape(-1, 2)).astype(int)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        if mask[xy[inside, 1], xy[inside, 0]].sum() > 3:
            continue
        tips = np.rint(uv[:, [4, 8]].reshape(-1, 2)).astype(int)
        tips = tips[(tips[:, 0] >= 0) & (tips[:, 0] < w) & (tips[:, 1] >= 0) & (tips[:, 1] < h)]
        if not len(tips):
            continue
        dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        distance = float(dist[tips[:, 1], tips[:, 0]].min())
        if distance > .15 * np.hypot(w, h):
            continue
        score = distance + 10 * (1 - float(candidate.get('predicted_iou', 0)))
        ranked.append((score, i, distance))
    if not ranked:
        raise ValueError('Automatic initialization found no reliable hand-adjacent object')
    score, index, distance = min(ranked)
    return np.asarray(candidates[index]['segmentation'], bool), dict(
        method='SAM2 automatic candidates + hand proximity heuristic',
        candidate_index=index, candidates_considered=len(candidates),
        distance_to_fingertip_px=distance, score=score,
        object_names_supplied=False, manual_clicks_used=False,
        target_identity_accuracy_verified=False)


def object_context_ict29(object_poses_camera, object_valid, native_times,
                         hand_poses_reference, hand_valid, grasps, target_times,
                         *, mean, std, camera_to_reference=None, static_camera=False):
    """Build 20 Hz ICT29 with stable object slots, preserving invalid intervals."""
    objects = np.asarray(object_poses_camera, float)
    valid = np.asarray(object_valid, bool)
    ts, target = np.asarray(native_times, float), np.asarray(target_times, float)
    if objects.ndim != 4 or objects.shape[2:] != (4, 4) or valid.shape != objects.shape[:2]:
        raise ValueError('Expected object poses [T,N,4,4] and matching masks')
    if len(ts) != len(objects) or not 1 <= objects.shape[1] <= 6:
        raise ValueError('Timestamps must align; ICT29 supports one to six object slots')
    if ts.ndim != 1 or len(ts) < 2 or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError('Native timestamps must be strictly increasing')
    if target.ndim != 1 or not len(target) or not np.isfinite(target).all() or np.any(np.diff(target) <= 0):
        raise ValueError('Target timestamps must be strictly increasing')
    if static_camera and camera_to_reference is not None:
        raise ValueError('Choose explicit camera transforms OR a static-camera declaration')
    if static_camera:
        camera_to_reference = np.broadcast_to(np.eye(4), (len(ts), 4, 4)).copy()
    if camera_to_reference is None:
        raise ValueError('Fixed-reference ICT requires camera transforms or an explicit static camera')
    cams = np.asarray(camera_to_reference, float)
    if cams.shape != (len(ts), 4, 4):
        raise ValueError('Camera transforms do not match the native object timeline')
    camera_valid = np.isfinite(cams).all((1, 2))
    for p in cams[camera_valid]:
        validate_pose(p)
    hposes, hv, grasp = np.asarray(hand_poses_reference), np.asarray(hand_valid, bool), np.asarray(grasps)
    if hposes.shape != (len(target), 2, 4, 4) or hv.shape != (len(target), 2) or grasp.shape != hv.shape:
        raise ValueError('Hands must use target timestamps and the same reference frame')
    sampled, masks = [], []
    for n in range(objects.shape[1]):
        pose, mask = resample_poses(cams @ objects[:, n], valid[:, n] & camera_valid, ts, target)
        sampled.append(pose); masks.append(mask)
    sampled, masks = np.stack(sampled, 1), np.stack(masks, 1)
    tokens = np.zeros((len(target), 8, 29), np.float32)
    token_mask = np.zeros((len(target), 8), bool)
    for i in range(len(target)):
        ids = np.flatnonzero(masks[i])
        hands = {s: {'T_hand_to_world': hposes[i, j], 'grasp': grasp[i, j]}
                 for j, s in enumerate(('left', 'right')) if hv[i, j]}
        record = {'metadata': {'world_transforms': {'cam0': np.eye(4)}, 'anchor_key': 'obj0'},
                  'entities': {'hands': hands, 'objects': {
                      f'obj{n}': {'T_obj_to_world': sampled[i, n]} for n in ids}}}
        row, row_valid = build_ict(record, mean, std, single_hand=False)
        slots = np.r_[0, 1, ids + 2]
        tokens[i, slots] = row[:len(slots)]
        token_mask[i, slots] = row_valid[:len(slots)]
    return dict(timestamps_s=target, ict29=tokens, mask29=token_mask,
                object_pose_reference=sampled, object_valid=masks)
