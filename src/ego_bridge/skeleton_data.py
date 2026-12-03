"""Vectorized simulation geometry -> HumanEgo-compatible explicit features."""
import numpy as np


def invert_poses(poses):
    out = np.broadcast_to(np.eye(4), poses.shape).copy()
    out[..., :3, :3] = poses[..., :3, :3].swapaxes(-1, -2)
    out[..., :3, 3] = -np.einsum('...ij,...j->...i', out[..., :3, :3], poses[..., :3, 3])
    return out


def poses9(poses, mean=None, std=None):
    mean = np.zeros(3, np.float32) if mean is None else np.asarray(mean, np.float32)
    std = np.ones(3, np.float32) if std is None else np.asarray(std, np.float32)
    if (mean.shape != (3,) or std.shape != (3,) or np.any(std <= 0)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()):
        raise ValueError('Expected shared 3D position statistics')
    x = poses[..., :3, :2].astype(np.float32).copy()
    a, b = x[..., 0], x[..., 1]
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    rot6 = np.stack([a, b], axis=-1).reshape(*poses.shape[:-2], 6)
    return np.concatenate([(poses[..., :3, 3].astype(np.float32) - mean) / (std + 1e-8), rot6], axis=-1)


def five_points_to_poses(points):
    if points.ndim != 3 or points.shape[1:] != (5, 3) or not np.isfinite(points).all():
        raise ValueError('Expected finite [T,5,3] points in one metric coordinate system')
    x = points[:, 3] - points[:, 1]
    nx = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(nx < 1e-5):
        raise ValueError('Degenerate equivalent finger baseline')
    x /= nx
    y = (points[:, 1] + points[:, 3]) * 0.5 - points[:, 0]
    y -= np.sum(x * y, axis=-1, keepdims=True) * x
    ny = np.linalg.norm(y, axis=-1, keepdims=True)
    if np.any(ny < 1e-5):
        raise ValueError('Degenerate wrist-to-finger direction')
    y /= ny
    out = np.broadcast_to(np.eye(4), (len(points), 4, 4)).copy()
    out[:, :3, :3] = np.stack([x, y, np.cross(x, y)], axis=-1)
    out[:, :3, 3] = (points[:, 2] + points[:, 4]) * 0.5
    return out


def encode_robot_sequence(hand, objects, grasp, reference, mean=None, std=None):
    """29D semantics are unchanged. M may exceed eight to avoid dropping objects.

    Slot 0 = absent left hand, 1 = right hand, 2 = anchor, then other entities.
    The 20D alternative uses slot 0 = right hand, 1 = anchor, then others.
    """
    t, n = objects.shape[:2]
    if hand.shape != (t, 4, 4) or objects.shape[2:] != (4, 4) or grasp.shape != (t,) or n < 1:
        raise ValueError('Inconsistent sequence geometry')
    if not all(np.isfinite(v).all() for v in [hand, objects, grasp, reference]):
        raise ValueError('Nonfinite sequence geometry')
    entities = np.concatenate([hand[:, None], objects], axis=1)
    absolute = poses9(invert_poses(reference)[None, None] @ entities, mean, std)
    relative = poses9(invert_poses(entities) @ hand[:, None], mean, std)
    count = max(8, n + 2)
    ict20 = np.zeros((t, count, 20), np.float32)
    ict29 = np.zeros((t, count, 29), np.float32)
    types = np.array([2, 3] + [4] * (n - 1), np.float32)
    ict20[:, :n+1, 0] = types
    ict29[:, 1:n+2, 0] = types
    ict20[:, :n+1, 1:10] = absolute
    ict29[:, 1:n+2, 1:10] = absolute
    ict20[:, :n+1, 10:19] = relative
    ict29[:, 1:n+2, 19:28] = relative
    ict20[:, :n+1, -1] = -1
    ict29[:, 1:n+2, -1] = -1
    ict20[:, 0, -1] = (grasp > 0.5).astype(np.float32)
    ict29[:, 1, -1] = (grasp > 0.5).astype(np.float32)
    pose10 = np.concatenate([absolute[:, 0], (grasp > 0.5)[:, None]], axis=-1).astype(np.float32)
    return dict(ict20=ict20, ict29=ict29, mask20=ict20[..., 0] != 0,
                mask29=ict29[..., 0] != 0, pose_grasp10=pose10)


def project_points(points, camera, K, width, height):
    world_to_camera = invert_poses(camera)
    camera_points = np.einsum('tij,tkj->tki', world_to_camera[:, :3, :3], points) + world_to_camera[:, None, :3, 3]
    z = camera_points[..., 2]
    projected = np.einsum('ij,tkj->tki', K, camera_points)
    uv = np.full((*z.shape, 2), np.nan, np.float32)
    front = z > 1e-6
    uv[front] = projected[front, :2] / z[front, None]
    inside = front & (uv[..., 0] >= 0) & (uv[..., 0] < width) & (uv[..., 1] >= 0) & (uv[..., 1] < height)
    # This mask tests projection bounds only, NOT visibility through occluders.
    return uv, z.astype(np.float32), inside


def motion_keyframes(poses, grasp, distance=0.03, angle_deg=20):
    """Deterministic diagnostic candidates; not a trained Jev selector."""
    chosen = [0]
    for i in range(1, len(poses)):
        previous = chosen[-1]
        rotation = poses[previous, :3, :3].T @ poses[i, :3, :3]
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
        changed = grasp[i] != grasp[i-1]
        if changed:
            if chosen[-1] != i-1:
                chosen.append(i-1)
            chosen.append(i)
        elif np.linalg.norm(poses[i, :3, 3] - poses[previous, :3, 3]) >= distance or angle >= angle_deg:
            chosen.append(i)
    if chosen[-1] != len(poses)-1:
        chosen.append(len(poses)-1)
    return np.asarray(chosen, np.int32)
