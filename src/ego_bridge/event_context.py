"""Event-adaptive demonstration sampling, shared by training and inference.

Only the supplied demonstration is inspected. A closed gripper held still is
not an event: dense regions surround opening/closing motion and state changes.
Original timestamps are retained; no trajectory is retimed or interpolated.
"""
from dataclasses import asdict, dataclass
import hashlib

import numpy as np

from .robotwin_data import REFERENCE_ID, context


@dataclass(frozen=True)
class EventSamplingConfig:
    max_frames: int = 32
    fps: float = 20.
    event_radius_seconds: float = .15
    gripper_delta: float = .02
    event_density: float = 8.


def event_context_indices(closed, config=EventSamplingConfig(), *, extra_anchors=()):
    closed = np.asarray(closed, dtype=np.float32)
    if (closed.ndim != 2 or closed.shape[1] != 2 or len(closed) < 2
            or not np.isfinite(closed).all() or closed.min() < 0 or closed.max() > 1):
        raise ValueError('Expected a complete finite [T,2] gripper demonstration in [0,1]')
    if (config.max_frames < 4 or config.fps <= 0 or config.event_radius_seconds < 0
            or not 0 < config.gripper_delta <= 1 or config.event_density <= 1):
        raise ValueError('Invalid event sampling configuration')
    n = len(closed)
    motion = np.flatnonzero(np.any(np.abs(np.diff(closed, axis=0)) >= config.gripper_delta, axis=1)) + 1
    flips = np.flatnonzero(np.any(np.diff(closed > .5, axis=0), axis=1)) + 1
    events = np.union1d(motion, flips)
    dense = np.zeros(n, bool)
    radius = int(np.ceil(config.event_radius_seconds * config.fps))
    anchors = {0, n - 1}
    if any(isinstance(i, bool) or int(i) != i or not 0 <= i < n for i in extra_anchors):
        raise ValueError('Extra anchor indices must be real frames inside the demonstration')
    anchors.update(int(i) for i in extra_anchors)
    for t in flips:
        anchors.update((int(t) - 1, int(t)))
    if len(events):
        # Preserve both ends of each continuous opening/closing interval too.
        runs = np.split(events, np.flatnonzero(np.diff(events) > 1) + 1)
        for run in runs:
            lo, hi = int(run[0]) - 1, int(run[-1])
            anchors.update((lo, hi))
            dense[max(0, lo - radius):min(n, hi + radius + 1)] = True
    if len(anchors) > config.max_frames:
        raise ValueError(f'{len(anchors)} mandatory gripper/end points exceed budget '
                         f'{config.max_frames}; increase max_frames, never silently drop events')
    # Farthest-point sampling in a weighted time coordinate allocates more
    # samples around events while still covering the entire ordinary motion.
    weights = np.where(dense, config.event_density, 1.)
    clock = np.r_[0., np.cumsum((weights[:-1] + weights[1:]) * .5)]
    chosen = sorted(anchors)
    distance = np.min(np.abs(clock[:, None] - clock[chosen]), axis=1)
    while len(chosen) < min(n, config.max_frames):
        pick = int(distance.argmax())
        chosen.append(pick)
        distance = np.minimum(distance, np.abs(clock - clock[pick]))
    indices = np.asarray(sorted(chosen), dtype=np.int32)
    return indices, dict(config=asdict(config), mandatory_indices=sorted(anchors),
                        motion_frames=motion.tolist(), state_changes=flips.tolist(),
                        dense_candidate_count=int(dense.sum()),
                        dense_selected_count=int(dense[indices].sum()),
                        ordinary_selected_count=int((~dense[indices]).sum()))


def demonstration_context(geometry, stats, config=EventSamplingConfig(), *, sampling_mode='event', time_mode='normalized'):
    tcp = np.asarray(geometry['tcp'], dtype=np.float32)
    closed = np.asarray(geometry['closed'], dtype=np.float32)
    if tcp.shape != (len(closed), 2, 4, 4) or not np.isfinite(tcp).all():
        raise ValueError('Expected finite [T,2,4,4] demonstration poses')
    rotation = tcp[..., :3, :3]
    if (not np.allclose(tcp[..., 3, :], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rotation.swapaxes(-1, -2) @ rotation, np.eye(3), atol=2e-4)
            or not np.allclose(np.linalg.det(rotation), 1, atol=2e-4)):
        raise ValueError('Demonstration poses must be rigid SE(3) transforms')
    indices, audit = event_context_indices(closed, config)
    if sampling_mode == 'uniform':
        indices = np.rint(np.linspace(0, len(closed)-1, len(indices))).astype(np.int32)
        audit.update(mode='uniform', dense_selected_count=None, ordinary_selected_count=None)
    elif sampling_mode != 'event':
        raise ValueError('Unknown context sampling mode')
    if time_mode == 'seconds':
        source_times = np.asarray(geometry.get('timestamp', np.arange(len(tcp))/config.fps), np.float32)
        if source_times.shape != (len(tcp),) or not np.isfinite(source_times).all() or np.any(np.diff(source_times) <= 0):
            raise ValueError('Real demonstration timestamps must increase')
        times = source_times[indices]
    elif time_mode == 'normalized':
        times = indices.astype(np.float32)/(len(tcp)-1)
    else:
        raise ValueError('Unknown context time mode')
    audit.update(sampling_mode=sampling_mode, time_mode=time_mode)
    ict, valid = context(dict(tcp=tcp, closed=closed), indices, stats)
    if valid[:, 2:].any() or np.any(ict[:, 2:]):
        raise ValueError('Object slots must remain masked')
    return dict(ict=ict, ict_valid=valid,
                context_times=times,
                reference_frame_id=REFERENCE_ID, frame_indices=indices,
                total_frames=len(tcp), sampling_audit=audit,
                trajectory_sha256=hashlib.sha256(tcp.tobytes() + closed.tobytes()).hexdigest())


def inference_condition(demonstration_a, stats, *, config=EventSamplingConfig(), device='cuda',
                        sampling_mode='event', time_mode='normalized', geometry_representation='relative',
                        bound_segment=None):
    import torch
    if bound_segment is not None:
        from .segment_conditioning import encode_bound
        encoded=encode_bound(demonstration_a,bound_segment,stats,config,sampling_mode)
    else:
        encoded = demonstration_context(demonstration_a, stats, config,
                                        sampling_mode=sampling_mode, time_mode=time_mode)
    if geometry_representation == 'absolute':
        encoded['ict'][..., 10:28] = 0
    elif geometry_representation != 'relative':
        raise ValueError('Unknown inference geometry representation')
    tensors = {k: torch.from_numpy(encoded[k])[None].to(device)
               for k in ('ict', 'ict_valid', 'context_times')}
    tensors['reference_frame_id'] = torch.tensor([REFERENCE_ID], device=device)
    return tensors, encoded
