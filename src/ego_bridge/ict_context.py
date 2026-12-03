"""ICT29 normalization and sparse context-frame selection.

These helpers are shared by the EGO encoders and the world-model data loaders.
They depend only on NumPy, so EGO preprocessing does not import any dataset
loader or training code.
"""
import numpy as np


def position_blocks(ict, mask):
    if ict.shape[:-1] != mask.shape or ict.shape[-1] != 29 or mask.dtype != bool:
        raise ValueError("Expected ICT29 and boolean entity mask")
    yield slice(1, 4), mask
    for kind, start in [(1, 10), (2, 19)]:
        present = ((ict[..., 0] == kind) & mask).any(-1)
        yield slice(start, start + 3), mask & present[..., None]


def normalize_ict(ict, mask, stats):
    result = ict.copy()
    mean, std = np.asarray(stats["mean"], np.float32), np.asarray(stats["std"], np.float32)
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid shared xyz normalization")
    for xyz, valid in position_blocks(ict, mask):
        block = result[..., xyz]
        block[valid] = (block[valid] - mean) / (std + 1e-8)
    result[~mask] = 0
    return result


def sparse_context_indices(keyframes, grasp, max_frames=32):
    """Keep gripper transitions and endpoints; thin remaining geometry frames."""
    if len(grasp) < 2 or max_frames < 2:
        raise ValueError("Context requires at least two frames")
    events = np.where(np.diff(grasp) != 0)[0]
    required = set([0, len(grasp) - 1, *events.tolist(), *(events + 1).tolist()])
    if len(required) > max_frames:
        raise ValueError(f"Gripper events exceed sparse context budget: {len(required)} > {max_frames}")
    candidates = sorted(set(int(i) for i in keyframes) - required)
    if any(i < 0 or i >= len(grasp) for i in candidates):
        raise ValueError("Invalid support keyframe index")
    capacity = max_frames - len(required)
    if len(candidates) > capacity:
        candidates = [candidates[i] for i in np.linspace(0, len(candidates) - 1, capacity, dtype=int)] if capacity else []
    return np.asarray(sorted(required | set(candidates)), dtype=np.int64)


def real_context_indices(keys, grasp, limit):
    """Fit long demonstrations while keeping selected events as pairs.

    Some long recordings have more gripper transitions than the entire context
    budget. Subsample complete transition pairs across the whole demonstration,
    retaining both endpoints. Action/video supervision is never subsampled by
    this context selection.
    """
    events = np.flatnonzero(np.diff(grasp) != 0) + 1
    required = np.unique(np.r_[0, len(grasp) - 1, events, events - 1])
    if len(required) <= limit:
        return sparse_context_indices(keys, grasp, limit)
    if limit < 4:
        raise ValueError('Context budget must fit endpoints and an event')
    count = (limit - 2) // 2
    chosen = events[np.linspace(0, len(events) - 1, count, dtype=int)]
    selected = set(np.r_[0, len(grasp) - 1, chosen, chosen - 1].tolist())
    remaining = sorted(set(np.asarray(keys).tolist()) - selected)
    spare = limit - len(selected)
    if remaining and spare:
        selected.update(remaining[i] for i in np.linspace(0, len(remaining) - 1, min(spare, len(remaining)), dtype=int))
    return np.asarray(sorted(selected), np.int32)
