from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ego_bridge.jev_stage_supervision import align_stages, different_task, segment_keyframes


def geometry(length):
    x = np.linspace(0, 1, length)
    tcp = np.tile(np.eye(4), (length, 2, 1, 1))
    tcp[:, 0, 0, 3] = .15 * x
    closed = np.zeros((length, 2))
    closed[:, 0] = (x >= .6).astype(float)
    return {"tcp": tcp, "closed": closed}


class StageTrainingTests(unittest.TestCase):
    def test_same_event_path_at_different_speeds_aligns(self):
        sa, sb, audit = align_stages(geometry(31), geometry(57))
        self.assertEqual(len(sa), 2)
        self.assertNotEqual(sa[0].end_frame, sb[0].end_frame)
        self.assertFalse(audit["equal_elapsed_time_used"])
        self.assertLess(max(audit["motion_dtw_costs"]), .1)

    def test_wrong_hand_event_is_rejected(self):
        a, b = geometry(31), geometry(57)
        b["closed"] = b["closed"][:, ::-1].copy()
        with self.assertRaisesRegex(ValueError, "event_sequence_mismatch"):
            align_stages(a, b)

    def test_semantic_negative_is_not_a_paraphrase(self):
        self.assertFalse(different_task("Lift a bottle", "Pick the drink bottle upright"))
        self.assertTrue(different_task("Lift a bottle", "Press the red button"))
        self.assertFalse(different_task("Do something", "Press the red button"))

    def test_frame_budget_keeps_endpoints_and_densifies_event(self):
        g = geometry(41)
        a, _, _ = align_stages(g, g)
        dense = segment_keyframes(g, a[0])
        sparse = segment_keyframes(g, a[1])
        self.assertGreater(len(dense), len(sparse))
        self.assertEqual(dense[0], a[0].start_frame)
        self.assertEqual(dense[-1], a[0].end_frame)
        self.assertLessEqual(len(dense), 6)


if __name__ == "__main__":
    unittest.main()
