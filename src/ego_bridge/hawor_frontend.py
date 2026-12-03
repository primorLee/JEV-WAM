"""HaWoR camera-space OpenPose21 predictions -> canonical gripper geometry.

The network estimates metric coordinates; these are not measured robot labels.
Only the shared deterministic geometry helpers are reused from reviv_frontend.
"""
from __future__ import annotations
import numpy as np
from .reviv_frontend import gripper_geometry, complete_ict29
from .schema import rotation6d, validate_pose

FIVE_POINT_INDICES = (0, 2, 4, 5, 8)
THUMB_INDEX_CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8))


def _resample(points, native_times, target_times):
    """No extrapolation or bridging invalid frames; preserve exact samples."""
    upper = np.searchsorted(native_times, target_times, side='left')
    upper = np.minimum(upper, len(native_times)-1)
    lower = np.maximum(upper-1, 0)
    sample = np.where(np.isclose(native_times[upper], target_times, atol=1e-8, rtol=0), upper, lower)
    exact = np.isclose(native_times[sample], target_times, atol=1e-8, rtol=0)
    out = np.full((len(target_times), *points.shape[1:]), np.nan)
    out[exact] = points[sample[exact]]
    between = ~exact
    alpha = (target_times[between]-native_times[lower[between]]) / (native_times[upper[between]]-native_times[lower[between]])
    out[between] = points[lower[between]]*(1-alpha[:, None, None]) + points[upper[between]]*alpha[:, None, None]
    return out


def convert_hand(joints_camera, valid, timestamps_s, *, target_fps=20.0,
                 camera_to_world=None, static_camera=False,
                 close_m=0.035, open_m=0.055):
    joints = np.asarray(joints_camera, np.float64)
    valid = np.asarray(valid, bool)
    ts = np.asarray(timestamps_s, np.float64)
    if joints.ndim != 3 or joints.shape[1:] != (21, 3) or len(joints) < 2:
        raise ValueError('Expected HaWoR OpenPose21 joints [T,21,3], T>=2')
    if ts.shape != (len(joints),) or valid.shape != ts.shape or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError('Masks and strictly increasing timestamps must match joints')
    if not np.isfinite(target_fps) or target_fps <= 0:
        raise ValueError('target_fps must be finite and positive')
    if camera_to_world is not None and static_camera:
        raise ValueError('Choose supplied camera poses or a declared static camera')
    five_native = joints[:, FIVE_POINT_INDICES].copy()
    observed = valid & np.isfinite(five_native).all((1, 2)) & (five_native[:, :, 2] > 1e-4).all(1)
    five_native[~observed] = np.nan
    count = int(np.floor((ts[-1]-ts[0])*target_fps + 1e-8))+1
    times = ts[0]+np.arange(count)/target_fps
    five = _resample(five_native, ts, times)
    geom = gripper_geometry(five, close_m=close_m, open_m=open_m)
    out = dict(timestamps_s=times, five_points_camera=five,
               hand_pose_camera=geom.pop('hand_pose'), **geom)
    pose10 = np.full((count, 10), np.nan, np.float32)
    for i in np.flatnonzero(out['geometry_valid']):
        p = out['hand_pose_camera'][i]
        pose10[i] = np.r_[p[:3, 3], rotation6d(p[:3, :3]), out['grasp_proxy'][i]]
    out['pose_grasp10_camera'] = pose10
    if static_camera:
        camera_to_world = np.repeat(np.eye(4)[None], len(joints), axis=0)
    if camera_to_world is not None:
        cams = np.asarray(camera_to_world, np.float64)
        if cams.shape != (len(joints), 4, 4):
            raise ValueError('Camera poses must match native HaWoR frames')
        for p in cams:
            validate_pose(p)
        rel = np.linalg.inv(cams[0])[None] @ cams
        native_ref = np.einsum('tij,tkj->tki', rel[:, :3, :3], five_native)+rel[:, None, :3, 3]
        five_ref = _resample(native_ref, ts, times)
        ref = gripper_geometry(five_ref, close_m=close_m, open_m=open_m)
        out.update(five_points_reference=five_ref, hand_pose_reference=ref['hand_pose'],
                   camera_to_reference_native=rel,
                   geometry_valid=out['geometry_valid'] & ref['geometry_valid'])
    return out
