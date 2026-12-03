"""Auditable event/motion pseudo-labels, never human-reviewed annotations.

Offline B trajectories are used only here to produce targets. The model receives
only current B RGB, an instruction, and independent demonstration candidates.
"""
from functools import lru_cache
import re

import numpy as np

from .jev import segment_demonstration

VERSION = "jev-event-motion-pseudolabel-v1"


def _features(geometry, lo, hi, count=24):
    # Sample a path by motion arc length, NOT elapsed-time fraction. A gripper
    # change contributes to arc length even when the TCP remains stationary.
    tcp = np.asarray(geometry["tcp"][lo:hi + 1], dtype=np.float64)
    gripper = np.asarray(geometry["closed"][lo:hi + 1], dtype=np.float64)
    pos = tcp[:, :, :3, 3] - tcp[0:1, :, :3, 3]
    rot = np.einsum("aij,tajk->taik", tcp[0, :, :3, :3].transpose(0, 2, 1),
                    tcp[:, :, :3, :3])
    rot6 = rot[:, :, :, :2].reshape(len(tcp), -1)
    points = np.concatenate((pos.reshape(len(tcp), -1) / .15,
                             (rot6 - rot6[:1]) / 2,
                             gripper * 2), axis=1)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    unique = np.r_[True, np.diff(arc) > 1e-9]
    if arc[-1] < 1e-8:
        return np.repeat(points[:1], count, axis=0)
    return np.stack([np.interp(np.linspace(0., arc[-1], count), arc[unique],
                               points[unique, j]) for j in range(points.shape[1])], axis=1)


def _dtw_cost(a, b):
    cost = np.linalg.norm(a[:, None] - b[None, :], axis=-1)
    dp = np.full((len(a) + 1, len(b) + 1), np.inf)
    dp[0, 0] = 0.
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[-1, -1] / max(len(a), len(b)))


def event_signature(geometry, segments, *, allow_analog_grippers=False):
    closed = np.asarray(geometry["closed"])
    # Ignore small analog jitter. Match which hand opened/closed, in order.
    def state(index):
        x = closed[index]
        if allow_analog_grippers:
            return tuple(int(v >= .5) for v in x)
        return tuple(-1 if .2 < v < .8 else int(v >= .8) for v in x)
    return tuple((state(s.start_frame), state(s.end_frame)) for s in segments)


def align_stages(a, b, *, max_candidates=16, max_cost=.75, allow_single_phase=False, allow_analog_grippers=False):
    sa = segment_demonstration(a, max_candidates=max_candidates)
    sb = segment_demonstration(b, max_candidates=max_candidates)
    if len(sa) < (1 if allow_single_phase else 2) or len(sa) != len(sb):
        raise ValueError("no_unambiguous_event_sequence")
    signature = event_signature(a, sa, allow_analog_grippers=allow_analog_grippers)
    if signature != event_signature(b, sb, allow_analog_grippers=allow_analog_grippers) or any(-1 in start + end for start, end in signature):
        raise ValueError("gripper_event_sequence_mismatch")
    costs = []
    for x, y in zip(sa, sb):
        aa = _features(a, x.start_frame, x.end_frame)
        bb = _features(b, y.start_frame, y.end_frame)
        cost = _dtw_cost(aa, bb)
        if not np.isfinite(cost) or cost > max_cost:
            raise ValueError("motion_alignment_uncertain")
        costs.append(round(cost, 6))
    return sa, sb, dict(source=VERSION, human_reviewed=False, event_signature=signature,
                        analog_gripper_policy='threshold0.5_with_continuous_DTW' if allow_analog_grippers else 'exclude_ambiguous_binary_state',
                        motion_dtw_costs=costs, max_accepted_cost=max_cost,
                        label_uses_offline_query_trajectory=True,
                        equal_elapsed_time_used=False)


def query_samples(query, stages, *, sparse_stride=20, dense_stride=5, boundary_margin=2):
    """Sparse 1 s queries; 0.25 s queries near gripper events and speed turns."""
    closed = np.asarray(query["closed"])
    n = len(closed)
    grip = np.flatnonzero(np.any(abs(np.diff(closed, axis=0)) >= .02, axis=1)) + 1
    speed = np.linalg.norm(np.diff(query["tcp"][:, :, :3, 3], axis=0), axis=-1).sum(axis=1)
    turns = np.flatnonzero(abs(np.diff(speed)) > .008) + 1
    selected = set(range(0, n - 3, sparse_stride))
    for event in np.union1d(grip, turns):
        selected.update(range(max(0, int(event) - 6), min(n - 3, int(event) + 7), dense_stride))
    # Make each confidently aligned stage observable even if it is < 1 second.
    for s in stages:
        if s.end_frame - s.start_frame > 2 * boundary_margin + 1:
            selected.add((s.start_frame + s.end_frame) // 2)
    result = []
    boundaries = [s.end_frame for s in stages[:-1]]
    for frame in sorted(selected):
        if any(abs(frame - t) <= boundary_margin for t in boundaries):
            continue
        stage = next((i for i, s in enumerate(stages)
                      if s.start_frame <= frame < s.end_frame), None)
        if stage is not None:
            result.append((frame, stage))
    return result


def segment_keyframes(geometry, segment):
    """Two frames for smooth motion, up to six around measured events."""
    lo, hi = segment.start_frame, segment.end_frame
    c = np.asarray(geometry["closed"][lo:hi + 1])
    events = np.flatnonzero(np.any(abs(np.diff(c, axis=0)) >= .02, axis=1)) + lo + 1
    pos = np.asarray(geometry["tcp"][lo:hi + 1, :, :3, 3])
    vel = np.diff(pos, axis=0)
    # A measured speed/direction change is a contact proxy, not a contact label.
    changes = np.linalg.norm(np.diff(vel, axis=0), axis=-1).sum(axis=1)
    turns = np.flatnonzero(changes > .01) + lo + 1
    focus = np.union1d(events, turns)
    if not len(focus):
        return [lo, hi]
    selected = {lo, hi}
    for event in (int(focus[0]), int(focus[-1])):
        selected.update((max(lo, event - 3), event, min(hi, event + 3)))
    # Six visual anchors fit the candidate budget; first/last are never dropped.
    chosen = sorted(selected)
    if len(chosen) > 6:
        chosen = [chosen[i] for i in np.rint(np.linspace(0, len(chosen) - 1, 6)).astype(int)]
    return chosen


_VERBS = {
    "pick": {"pick", "lift", "grab", "grasp", "raise", "take"},
    "place": {"place", "put", "set", "position", "transfer", "move", "transport"},
    "stack": {"stack", "pile"},
    "press": {"press", "push", "click"},
    "open": {"open", "pull"},
    "close": {"close", "shut"},
    "insert": {"insert", "plug", "fit", "slide"},
    "rotate": {"rotate", "turn", "twist", "flip"},
    "handover": {"handover", "pass", "hand"},
    "pour": {"pour", "dump"},
    "shake": {"shake"},
}
_OBJECTS = {
    "bottle": {"bottle", "bottles"},
    "cup": {"cup", "cups", "mug", "mugs"},
    "block": {"block", "blocks", "cube", "cubes", "brick", "bricks"},
    "drawer": {"drawer", "drawers"},
    "button": {"button", "buttons"},
    "ball": {"ball", "balls"},
    "fruit": {"apple", "banana", "orange", "fruit"},
    "shoe": {"shoe", "shoes"},
    "hammer": {"hammer"},
    "bowl": {"bowl", "bowls"},
    "plate": {"plate", "plates", "dish"},
    "pot": {"pot", "pan"},
    "tool": {"screwdriver", "wrench", "pliers"},
    "paper": {"paper", "tissue"},
    "box": {"box", "container", "basket"},
    "switch": {"switch", "lever"},
    "book": {"book", "books"},
}


@lru_cache(maxsize=32768)
def semantic_signature(instruction):
    words = set(re.findall(r"[a-z]+", instruction.lower()))
    return ({k for k, v in _VERBS.items() if words & v},
            {k for k, v in _OBJECTS.items() if words & v})


def different_task(a, b):
    """Conservative semantic negatives; a different paraphrase alone is insufficient."""
    va, oa = semantic_signature(a)
    vb, ob = semantic_signature(b)
    return bool(va and vb and oa and ob and not va & vb and not oa & ob)
