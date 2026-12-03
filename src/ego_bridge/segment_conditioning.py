"""Content-bound A segments and the shared offline continuation labels."""
from dataclasses import asdict, dataclass
import hashlib

import numpy as np

from .event_context import EventSamplingConfig, demonstration_context
from .jev import segment_demonstration
from .jev_stage_supervision import align_stages


@dataclass(frozen=True)
class BoundSegment:
    episode_id: str
    geometry_sha256: str
    start_frame: int
    end_frame: int
    fps: float = 20.

    @property
    def segment_id(self):
        payload = f'{self.episode_id}:{self.geometry_sha256}:{self.start_frame}:{self.end_frame}:{self.fps}'
        return 'S'+hashlib.sha256(payload.encode()).hexdigest()[:24]

    def record(self):
        return dict(asdict(self), segment_id=self.segment_id,
                    start_seconds=self.start_frame/self.fps, end_seconds=self.end_frame/self.fps)


def candidates(row, geometry, segmentation='event'):
    original = segment_demonstration(geometry, max_candidates=256)
    bounds = [(item.start_frame, item.end_frame) for item in original]
    if segmentation == 'equal':
        edges = np.rint(np.linspace(0, len(geometry['closed'])-1, len(bounds)+1)).astype(int)
        bounds = list(zip(edges[:-1], edges[1:]))
    elif segmentation != 'event':
        raise ValueError('Unknown segmentation')
    return [BoundSegment(row['id'], row['sha256'], int(lo), int(hi)) for lo, hi in bounds]


def encode_bound(geometry, bound, stats, sampling=EventSamplingConfig(), sampling_mode='event'):
    if not 0 <= bound.start_frame < bound.end_frame < len(geometry['closed']):
        raise ValueError('Bound A interval is outside the demonstration')
    indices = slice(bound.start_frame, bound.end_frame+1)
    part = {key: geometry[key][indices] for key in ('tcp', 'closed')}
    source_times = np.asarray(geometry.get('timestamp', np.arange(len(geometry['closed']))/bound.fps))
    part['timestamp'] = source_times[indices]
    encoded = demonstration_context(part, stats, sampling, sampling_mode=sampling_mode, time_mode='seconds')
    encoded['frame_indices'] += bound.start_frame
    encoded.update(segment=bound.record(), total_frames=len(geometry['closed']),
                   requires_wam_segment_adaptation=True)
    return encoded


def continuation_labels(a_row, b_row, a, b, starts, *, segmentation='event', boundary_margin=2):
    """Offline next-action labels; no B future field is returned as an input.

    Event sequence and motion DTW establish correspondence. Until the next
    boundary has been observed, the next action continues the matched interval.
    Ambiguous boundary windows are excluded from the shared four-group panel.
    """
    sa, sb, audit = align_stages(a, b, max_candidates=256, allow_single_phase=True, allow_analog_grippers=True)
    audit['single_phase_demonstration'] = len(sa) == 1
    bound = candidates(a_row, a, segmentation)
    result = []
    for current in starts:
        if any(abs(current-s.end_frame) <= boundary_margin for s in sb[:-1]):
            continue
        stage = next((i for i, s in enumerate(sb) if s.start_frame <= current < s.end_frame), None)
        if stage is None:
            continue
        chosen = bound[stage]
        if segmentation == 'equal':
            # Transfer the DTW-matched event interval's physical progress; do
            # not divide the whole B episode into elapsed-time percentages.
            from .jev_stage_supervision import _features
            aa = _features(a, sa[stage].start_frame, sa[stage].end_frame, count=48)
            bb = _features(b, sb[stage].start_frame, current+1, count=48)
            distances = np.linalg.norm(aa-bb[-1], axis=-1)
            endpoint = sa[stage].start_frame + int(distances.argmin())*(sa[stage].end_frame-sa[stage].start_frame)/47
            chosen = next((s for s in bound if s.start_frame <= endpoint < s.end_frame), bound[-1])
        result.append(dict(query_id=b_row['id'], support_id=a_row['id'], query_frame=int(current),
            query_sha256=b_row['sha256'], support_sha256=a_row['sha256'],
            segment=chosen.record(), accepted_segment_ids=[chosen.segment_id],
            source='event-sequence-and-motion-dtw-next-continuation-v2', human_reviewed=False,
            offline_query_future_used_for_labels=True, query_future_in_model_inputs=False,
            matched_query_interval=[sb[stage].start_frame, sb[stage].end_frame],
            alignment=audit, split=b_row['split']))
    return result
