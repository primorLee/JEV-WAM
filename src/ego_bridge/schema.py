"""Explicit poses and ICTs. No latent inference or RGB pose estimation here.

Reference: TX-Leo/HumanEgo e61751ef36cc6c9077145debdb14d45e53f25768.
Important: the six rotation entries are interleaved columns, not two
concatenated columns. Grasp is 1=closed and 0=open in the training code.
"""
import numpy as np


def validate_pose(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("Expected a finite 4x4 pose")
    r = value[:3, :3]
    if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("Invalid homogeneous pose")
    if not np.allclose(r.T @ r, np.eye(3), atol=2e-5) or not np.isclose(np.linalg.det(r), 1, atol=2e-5):
        raise ValueError("Rotation must be right-handed and orthonormal")
    return value


def rotation6d(rotation):
    # Match upstream float32 Gram-Schmidt and row-major flattening exactly.
    x = np.asarray(rotation, dtype=np.float32)[:, :2].copy()
    a = x[:, 0]
    b = x[:, 1]
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b - np.dot(a, b) * a
    b = b / (np.linalg.norm(b) + 1e-8)
    return np.stack([a, b], axis=1).reshape(6).astype(np.float32)


def encode_pose(transform, mean, std):
    t = validate_pose(transform)
    mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Provide finite shared 3D position statistics with positive std")
    return np.concatenate([(t[:3, 3].astype(np.float32) - mean) / (std + 1e-8), rotation6d(t[:3, :3])])


def build_ict(record, mean, std, *, single_hand=True, side="right", max_tokens=8, frame="camera_frame"):
    """Same object-centric 20D/29D semantics as HumanEgo's dataloader.

    Absent hands remain masked. Objects are anchor first, then insertion order.
    This adapter refuses token truncation instead of silently losing objects.
    """
    if side not in {"right", "left"} or frame not in {"camera_frame", "anchor_frame"}:
        raise ValueError("Unsupported side/reference frame")
    sides = [side] if single_hand else ["left", "right"]
    dim = 20 if single_hand else 29
    hands = record["entities"].get("hands") or {}
    objects = record["entities"].get("objects") or {}
    ref = "cam0" if frame == "camera_frame" else "virtual_static_anchor"
    world_to_ref = np.linalg.inv(validate_pose(record["metadata"]["world_transforms"][ref]))
    transforms = {s: validate_pose(v["T_hand_to_world"]) for s, v in hands.items()}

    def relation(entity):
        inv = np.linalg.inv(entity)
        return np.concatenate([encode_pose(inv @ transforms[s], mean, std) if s in transforms else np.zeros(9, np.float32) for s in sides])

    tokens = []
    for s in sides:
        if s not in hands:
            tokens.append(np.zeros(dim, np.float32))
            continue
        t = transforms[s]
        tokens.append(np.concatenate([[1 if s == "left" else 2], encode_pose(world_to_ref @ t, mean, std), relation(t), [float(hands[s]["grasp"] > .5)]]))
    anchor = record["metadata"].get("anchor_key", "obj1")
    ordered = ([anchor] if anchor in objects else []) + [k for k in objects if k != anchor]
    for key in ordered:
        t = validate_pose(objects[key]["T_obj_to_world"])
        tokens.append(np.concatenate([[3 if key == anchor else 4], encode_pose(world_to_ref @ t, mean, std), relation(t), [-1.0]]))
    if len(tokens) > max_tokens:
        raise ValueError("More entities than token capacity; select objects explicitly")
    result = np.zeros((max_tokens, dim), np.float32)
    result[:len(tokens)] = tokens
    return result, result[:, 0] != 0


def human_pose_from_five_points(points_m):
    """wrist, thumb MCP, thumb tip, index MCP, index tip in ONE metric frame.

    The RGB estimator must supply metric points and camera motion/scale handling;
    this function deliberately does not pretend normalized RGB keypoints are meters.
    """
    points = np.asarray(points_m, np.float64)
    if points.shape != (5, 3) or not np.isfinite(points).all():
        raise ValueError("Expected five finite 3D points in meters")
    wrist, thumb_mcp, thumb_tip, index_mcp, index_tip = points
    x = index_mcp - thumb_mcp
    if np.linalg.norm(x) < 1e-5:
        raise ValueError("Degenerate finger baseline")
    x /= np.linalg.norm(x)
    y = (thumb_mcp + index_mcp) * .5 - wrist
    y -= np.dot(x, y) * x
    if np.linalg.norm(y) < 1e-5:
        raise ValueError("Degenerate wrist-to-finger axis")
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    t = np.eye(4)
    t[:3, :3] = np.stack([x, y, z], axis=1)
    t[:3, 3] = (thumb_tip + index_tip) * .5
    return validate_pose(t), float(np.linalg.norm(thumb_tip-index_tip))
