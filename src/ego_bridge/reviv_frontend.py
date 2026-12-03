"""ReViV predictions -> the existing explicit canonical gripper convention.

ReViV code revision: 9542b51c1bc948eab7e08938bcbea7d17a24e251.
Its joints are optical-camera xyz in metres, not ICT tokens. Joint ordering is
the MANO ordering documented in demo_vis_hand.py, NOT MediaPipe ordering.
This module does not estimate object poses or certify monocular metric accuracy.
"""
from __future__ import annotations

import numpy as np

from .schema import build_ict, human_pose_from_five_points, validate_pose

# MANO thumb chain: wrist, CMC, MCP, IP, tip = 0,13,14,15,16.
# Index chain: wrist, MCP, PIP, DIP, tip = 0,1,2,3,17.
FIVE_POINT_INDICES = (0, 14, 16, 1, 17)
THUMB_INDEX_CHAINS = ((0, 13, 14, 15, 16), (0, 1, 2, 3, 17))
NATIVE_FPS = 30.0


def decode_camera9(camera9):
    """ReViV camera packing is two concatenated columns + xyz, unlike ICT6d.

    Matches official demo_vis.decode_camera_9d and CamTrajDataset.canonicalize.
    Returned poses map each optical camera to the clip's canonical frame.
    """
    x = np.asarray(camera9, np.float64)
    if x.ndim != 2 or x.shape[1] != 9 or not np.isfinite(x).all():
        raise ValueError('Expected finite ReViV camera predictions [T,9]')
    a, b = x[:, :3].copy(), x[:, 3:6].copy()
    lengths = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(lengths < 1e-7):
        raise ValueError('Degenerate camera rotation')
    a /= lengths
    b -= np.sum(a * b, axis=1, keepdims=True) * a
    lengths = np.linalg.norm(b, axis=1, keepdims=True)
    if np.any(lengths < 1e-7):
        raise ValueError('Degenerate camera rotation')
    b /= lengths
    poses = np.repeat(np.eye(4)[None], len(x), axis=0)
    poses[:, :3, :3] = np.stack([a, b, np.cross(a, b)], axis=-1)
    poses[:, :3, 3] = x[:, 6:9]
    return poses


def resample_points(points, *, source_fps=NATIVE_FPS, target_fps=20.0):
    """Interpolate within available timestamps; never extrapolate clip ends."""
    points = np.asarray(points, np.float64)
    if points.ndim != 3 or points.shape[-1] != 3 or len(points) < 2:
        raise ValueError('Expected at least two point frames [T,J,3]')
    if not (np.isfinite(source_fps) and np.isfinite(target_fps) and source_fps > 0 and target_fps > 0):
        raise ValueError('Frame rates must be finite and positive')
    count = int(np.floor((len(points) - 1) / source_fps * target_fps + 1e-8)) + 1
    times = np.arange(count, dtype=np.float64) / target_fps
    positions = np.minimum(times * source_fps, len(points) - 1)
    lo = np.floor(positions + 1e-9).astype(int)
    hi = np.ceil(positions - 1e-9).astype(int)
    alpha = (positions - lo)[:, None, None]
    result = points[lo] * (1 - alpha) + points[hi] * alpha
    # Invalid endpoints remain NaN; no interpolation across missing frames.
    return times, result


def gripper_geometry(five_points, *, close_m=0.035, open_m=0.055):
    """Geometric pose + a threshold-based pinch proxy, not measured contact."""
    if not (np.isfinite(close_m) and np.isfinite(open_m) and 0 < close_m < open_m):
        raise ValueError('Require 0 < close_m < open_m')
    points = np.asarray(five_points, np.float64)
    if points.ndim != 3 or points.shape[1:] != (5, 3):
        raise ValueError('Expected [T,5,3] points')
    poses = np.full((len(points), 4, 4), np.nan)
    aperture = np.full(len(points), np.nan)
    valid = np.zeros(len(points), bool)
    grasp = np.full(len(points), np.nan, np.float32)
    state = None
    for i, frame in enumerate(points):
        try:
            poses[i], aperture[i] = human_pose_from_five_points(frame)
        except ValueError:
            state = None
            continue
        valid[i] = True
        if state is None:
            state = aperture[i] <= (close_m + open_m) * .5
        elif aperture[i] <= close_m:
            state = True
        elif aperture[i] >= open_m:
            state = False
        grasp[i] = float(state)
    return {'hand_pose':poses,'aperture_m':aperture,'geometry_valid':valid,'grasp_proxy':grasp}


def convert_hand(joints_camera, *, source_fps=NATIVE_FPS, target_fps=20.0,
                 camera_to_world=None, camera9=None, static_camera=False,
                 close_m=0.035, open_m=0.055):
    """Convert one hand; a moving camera needs its own predicted/measured poses.

    Camera predictions are expressed relative to their own first camera. They
    are not asserted to be metrically calibrated. With no camera input, only
    per-frame camera-space geometry is produced, never a fictitious world path.
    """
    joints = np.asarray(joints_camera, np.float64)
    if joints.ndim != 3 or joints.shape[1:] != (21, 3):
        raise ValueError('Expected ReViV hand output [T,21,3], already denormalized to metres')
    if sum([camera_to_world is not None, camera9 is not None, bool(static_camera)]) > 1:
        raise ValueError('Choose one camera source')
    five_native = joints[:, FIVE_POINT_INDICES].copy()
    native_valid = np.isfinite(five_native).all(axis=(1,2)) & (five_native[:,:,2] > 1e-4).all(axis=1)
    five_native[~native_valid] = np.nan
    times, five = resample_points(five_native, source_fps=source_fps, target_fps=target_fps)
    geometry = gripper_geometry(five, close_m=close_m, open_m=open_m)
    out = {'timestamps_s':times, 'five_points_camera':five,
           'hand_pose_camera':geometry.pop('hand_pose'), **geometry}
    if camera9 is not None:
        camera_to_world = decode_camera9(camera9)
    elif static_camera:
        camera_to_world = np.repeat(np.eye(4)[None], len(joints), axis=0)
    if camera_to_world is not None:
        cams = np.asarray(camera_to_world, np.float64)
        if cams.shape != (len(joints),4,4):
            raise ValueError('Camera poses must align with native 30 Hz hand frames')
        for pose in cams:
            validate_pose(pose)
        camera_to_reference = np.linalg.inv(cams[0])[None] @ cams
        points_reference = np.einsum('tij,tkj->tki',camera_to_reference[:,:3,:3],five_native) + camera_to_reference[:,:3,3][:,None]
        _, five_ref = resample_points(points_reference,source_fps=source_fps,target_fps=target_fps)
        ref = gripper_geometry(five_ref,close_m=close_m,open_m=open_m)
        out.update(five_points_reference=five_ref, hand_pose_reference=ref['hand_pose'],
                   camera_to_reference_native=camera_to_reference,
                   geometry_valid=out['geometry_valid'] & ref['geometry_valid'])
    return out


def complete_ict29(geometry, object_poses_reference, *, side, mean, std, anchor_index=0):
    """Use separately obtained object poses to build exactly the current ICT29.

    Object poses must share the hand's fixed first-camera reference and sampled
    timestamps. No identity object poses or zero-filled relations are invented.
    The hand estimate may be geometrically valid without being visibly tracked.
    """
    if side not in ('left','right'):
        raise ValueError('Specify the actual anatomical hand side')
    if 'hand_pose_reference' not in geometry:
        raise ValueError('Fixed reference requires camera poses or an explicit static camera')
    poses = geometry['hand_pose_reference']
    objects = np.asarray(object_poses_reference, np.float64)
    if objects.ndim != 4 or objects.shape[0] != len(poses) or objects.shape[2:] != (4,4) or objects.shape[1] < 1:
        raise ValueError('Full ICT29 requires aligned object poses [T,N,4,4], N>=1')
    if not 0 <= anchor_index < objects.shape[1]:
        raise ValueError('Invalid object anchor index')
    for pose in objects.reshape(-1,4,4):
        validate_pose(pose)
    tokens, masks = [], []
    for i, hand in enumerate(poses):
        hands = {side:{'T_hand_to_world':hand,'grasp':geometry['grasp_proxy'][i]}} if geometry['geometry_valid'][i] else {}
        record = {'metadata':{'world_transforms':{'cam0':np.eye(4)},'anchor_key':f'obj{anchor_index}'},
                  'entities':{'hands':hands,'objects':{f'obj{k}':{'T_obj_to_world':p} for k,p in enumerate(objects[i])}}}
        t,m = build_ict(record,mean,std,single_hand=False,max_tokens=max(8,2+objects.shape[1]))
        tokens.append(t); masks.append(m)
    return np.stack(tokens), np.stack(masks)
