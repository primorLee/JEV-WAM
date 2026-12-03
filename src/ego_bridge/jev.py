"""JEV candidate and decision contracts, independent of the world action model.

Candidate boundaries are mechanical gripper events, not semantic stage labels.
No query future or query duration is accepted by the model request interface.
"""
from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np

from .event_context import EventSamplingConfig, demonstration_context


DECISIONS = ('select', 'reobserve', 'stop')


@dataclass(frozen=True)
class Segment:
    segment_id: str
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class Decision:
    action: str
    segment_id: str | None = None

    def validate(self, candidates):
        ids = [s.segment_id for s in candidates]
        if len(ids) != len(set(ids)) or not ids:
            raise ValueError('Candidate IDs must be nonempty and unique')
        if (not isinstance(self.action, str) or self.action not in DECISIONS
                or (self.segment_id is not None and not isinstance(self.segment_id, str))):
            raise ValueError('Unknown JEV action')
        if self.action == 'select':
            if self.segment_id not in ids:
                raise ValueError('Selected segment is not a candidate')
        elif self.segment_id is not None:
            raise ValueError('Only select may specify a segment')
        return self


def parse_decision(raw, candidates):
    """Accept one JSON object, without Markdown, free text or extra commands."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate decision field')
            result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict) or set(value) != {'action', 'segment_id'}:
        raise ValueError('Expected exactly action and segment_id')
    if not isinstance(value['action'], str) or (
            value['segment_id'] is not None and not isinstance(value['segment_id'], str)):
        raise ValueError('Invalid decision field types')
    return Decision(**value).validate(candidates)


def token_choice_constraint(token_sequences, *, prompt_length, eos_token_ids):
    """Prefix trie for an enumerated decision set, compatible with HF generate.

    Output legality is constrained, not semantic correctness or calibration.
    """
    if (prompt_length < 0 or not token_sequences or any(not sequence for sequence in token_sequences)
            or not eos_token_ids):
        raise ValueError('Nonempty complete token choices, prompt length and EOS required')
    terminal, trie = None, {}
    for sequence in token_sequences:
        node = trie
        for token in sequence:
            node = node.setdefault(int(token), {})
        node[terminal] = True

    def allowed(batch_id, input_ids):
        node = trie
        for token in input_ids[prompt_length:].tolist():
            if int(token) not in node:
                raise ValueError('Generated decision left the token choice trie')
            node = node[int(token)]
        result = [token for token in node if token is not terminal]
        if terminal in node:
            result.extend(int(token) for token in eos_token_ids)
        return sorted(set(result))
    return allowed


def segment_demonstration(geometry, *, gripper_delta=.02, max_candidates=16):
    """Partition A at the end of each continuous gripper change interval.

    Adjacent closed intervals share their endpoint; nothing is discarded.
    Excess candidates require an explicit larger budget, never truncation.
    An event-free demonstration remains one whole-demo candidate.
    """
    closed = np.asarray(geometry['closed'], dtype=np.float32)
    if (closed.ndim != 2 or closed.shape[1] != 2 or len(closed) < 2
            or not np.isfinite(closed).all() or np.any((closed < 0) | (closed > 1))):
        raise ValueError('Expected finite A grippers [T,2] in [0,1]')
    if not 0 < gripper_delta <= 1 or max_candidates < 1:
        raise ValueError('Invalid segmentation budget or threshold')
    motion = np.any(np.abs(np.diff(closed, axis=0)) >= gripper_delta, axis=1)
    flips = np.any(np.diff(closed > .5, axis=0), axis=1)
    events = np.flatnonzero(motion | flips) + 1
    runs = np.split(events, np.flatnonzero(np.diff(events) > 1) + 1) if len(events) else []
    boundaries = sorted({0, len(closed) - 1, *(int(run[-1]) for run in runs)})
    segments = [Segment(f'A{i:03d}', lo, hi)
                for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:]))]
    if len(segments) > max_candidates:
        raise ValueError(f'{len(segments)} event segments exceed {max_candidates}; '
                         'increase the budget, never silently drop events')
    return segments


def candidate_fingerprint(segments, support_sha256):
    payload = dict(support_sha256=support_sha256,
                   segments=[asdict(s) for s in segments], schema='jev-event-candidates-v1')
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def encode_segment(geometry, segment, stats, sampling=EventSamplingConfig()):
    """Return ICT29 of one A segment with original A-relative times.

    Segments that condition the world action model are encoded with
    ``segment_conditioning.encode_bound``.
    """
    n = len(geometry['closed'])
    if not 0 <= segment.start_frame < segment.end_frame < n:
        raise ValueError('Invalid A segment interval')
    part = {key: geometry[key][segment.start_frame:segment.end_frame + 1]
            for key in ('tcp', 'closed')}
    encoded = demonstration_context(part, stats, sampling)
    indices = encoded['frame_indices'] + segment.start_frame
    encoded.update(frame_indices=indices,
                   context_times=indices.astype(np.float32) / (n - 1),
                   total_frames=n, segment=asdict(segment),
                   requires_wam_segment_adaptation=True)
    return encoded


def candidate_summary(geometry, segment, fps=20.):
    """Small physical-unit table for the VLM; numeric geometry is not an image."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Positive finite sampling rate required')
    tcp, closed = np.asarray(geometry['tcp']), np.asarray(geometry['closed'])
    lo, hi = segment.start_frame, segment.end_frame
    if (tcp.shape != (len(closed), 2, 4, 4) or not np.isfinite(tcp).all()
            or not 0 <= lo < hi < len(closed)):
        raise ValueError('Invalid A poses or segment')
    delta = tcp[hi, :, :3, 3] - tcp[lo, :, :3, 3]
    return dict(segment_id=segment.segment_id, duration_seconds=round((hi-lo)/fps, 4),
                left_displacement_m=np.round(delta[0], 4).tolist(),
                right_displacement_m=np.round(delta[1], 4).tolist(),
                start_closed=np.round(closed[lo], 4).tolist(),
                end_closed=np.round(closed[hi], 4).tolist())


def causal_history_indices(current_frame, *, history_frames=21, sampled_frames=3):
    if (isinstance(current_frame, bool) or not isinstance(current_frame, (int, np.integer))
            or current_frame < 0 or history_frames < 1
            or not 1 <= sampled_frames <= history_frames):
        raise ValueError('Invalid causal history request')
    offsets = np.rint(np.linspace(-history_frames+1, 0, sampled_frames)).astype(np.int64)
    # A one-image request means current, not the oldest image in the window.
    if sampled_frames == 1:
        offsets[:] = 0
    timeline = current_frame + offsets
    return np.maximum(timeline, 0), timeline >= 0


def require_segment_adapted_wam(*, segment_conditioning_verified=False):
    if not segment_conditioning_verified:
        raise ValueError('Segment dispatch requires a world action model trained '
                         'with segment conditioning')
