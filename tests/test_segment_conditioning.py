from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'src')]
from test_jev_stage_training import geometry
from ego_bridge.segment_conditioning import candidates, encode_bound, continuation_labels
from ego_bridge.event_context import demonstration_context, EventSamplingConfig
from ego_bridge.event_context import event_context_indices


class SegmentConditioningTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = geometry(41), geometry(71)
        self.a['timestamp'] = np.arange(41, dtype=np.float32)/20
        self.b['timestamp'] = np.arange(71, dtype=np.float32)/20
        self.ar = dict(id='robotwin/00001', sha256='a'*64, split='train')
        self.br = dict(id='robotwin/00002', sha256='b'*64, split='train')
        self.stats = dict(mean=[0, 0, 0], std=[1, 1, 1])

    def test_selected_id_binds_same_A_frames_after_permutation(self):
        bank = candidates(self.ar, self.a)
        selected = bank[-1].segment_id
        first = {s.segment_id: s for s in bank}[selected]
        second = {s.segment_id: s for s in reversed(bank)}[selected]
        np.testing.assert_array_equal(encode_bound(self.a, first, self.stats)['ict'],
                                      encode_bound(self.a, second, self.stats)['ict'])
        encoded = encode_bound(self.a, first, self.stats)
        self.assertEqual(encoded['frame_indices'][0], first.start_frame)
        self.assertEqual(encoded['frame_indices'][-1], first.end_frame)
        np.testing.assert_allclose(encoded['context_times'], encoded['frame_indices']/20)
        self.assertFalse(encoded['ict_valid'][:, 2:].any())
        self.assertFalse(encoded['ict'][:, 2:].any())

    def test_equal_segmentation_preserves_K_and_changes_bound_identity(self):
        event, equal = candidates(self.ar, self.a), candidates(self.ar, self.a, 'equal')
        self.assertEqual(len(event), len(equal))
        self.assertNotEqual(event[0].end_frame, equal[0].end_frame)
        self.assertNotEqual(event[0].segment_id, equal[0].segment_id)
        labels = continuation_labels(self.ar, self.br, self.a, self.b, range(0, 66, 5), segmentation='equal')
        self.assertTrue(labels)
        valid = {s.segment_id for s in equal}
        self.assertTrue(all(set(x['accepted_segment_ids']) <= valid for x in labels))

    def test_next_motion_labels_bind_A_at_different_B_speed(self):
        labels = continuation_labels(self.ar, self.br, self.a, self.b, range(0, 66, 5))
        self.assertTrue(labels)
        self.assertTrue(all(x['segment']['episode_id'] == self.ar['id'] for x in labels))
        self.assertTrue(all(not x['query_future_in_model_inputs'] for x in labels))
        self.assertTrue(all(not x['human_reviewed'] for x in labels))
        self.assertEqual(labels[-1]['segment']['start_frame'], candidates(self.ar, self.a)[-1].start_frame)

    def test_uniform_control_matches_point_budget_and_true_seconds(self):
        config = EventSamplingConfig(max_frames=16)
        event = demonstration_context(self.a, self.stats, config, time_mode='seconds')
        uniform = demonstration_context(self.a, self.stats, config, sampling_mode='uniform', time_mode='seconds')
        self.assertEqual(event['ict'].shape, uniform['ict'].shape)
        np.testing.assert_allclose(uniform['context_times'], uniform['frame_indices']/20)
        self.assertGreater(float(uniform['context_times'][-1]), 1)

    def test_visual_anchors_are_reserved_before_filling_temporal_budget(self):
        closed = np.zeros((300, 2), np.float32)
        closed[120:180, 0] = 1
        anchors = [0, 117, 120, 123, 179, 299]
        selected, audit = event_context_indices(closed, EventSamplingConfig(max_frames=64), extra_anchors=anchors)
        self.assertEqual(len(selected), 64)
        self.assertTrue(set(anchors) <= set(selected))

    def test_continuous_half_closed_grasp_is_not_discarded(self):
        self.a['closed'] *= .6
        self.b['closed'] *= .6
        labels = continuation_labels(self.ar, self.br, self.a, self.b, range(0, 66, 5))
        self.assertTrue(labels)
        self.assertEqual(labels[0]['alignment']['analog_gripper_policy'],'threshold0.5_with_continuous_DTW')


if __name__ == '__main__':
    unittest.main()
