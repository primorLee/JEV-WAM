import hashlib
import json
import numpy as np
import pytest
from ego_bridge.point2pose_frontend import (
    load_rgbd_manifest, compose_object_poses, object_context_ict29, select_interaction_mask)


def test_motion_is_composed_with_initial_object_frame_in_correct_order():
    initial = np.eye(4)[None]
    initial[0, :3, 3] = [1, 2, 3]
    motion = np.eye(4)[None, None]
    motion[0, 0, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    motion[0, 0, :3, 3] = [.1, .2, .3]
    pose, valid = compose_object_poses(motion, initial, [[False]])
    np.testing.assert_allclose(pose[0, 0, :3, 3], [-1.9, 1.2, 3.3])
    assert valid[0, 0]


def test_lost_held_pose_and_bad_rotation_are_not_valid_labels():
    motion = np.tile(np.eye(4), (3, 1, 1, 1))
    motion[2, 0, 0, 0] = 2
    pose, valid = compose_object_poses(motion, np.eye(4)[None], [[False], [True], [False]])
    np.testing.assert_array_equal(valid[:, 0], [True, False, False])
    assert np.isnan(pose[1:]).all()


def context(objects, valid, times, targets=None, **kwargs):
    targets = np.asarray(times if targets is None else targets)
    hp = np.tile(np.eye(4), (len(targets), 2, 1, 1))
    hp[:, 1, :3, 3] = [.1, .2, 1]
    hv = np.tile([False, True], (len(targets), 1))
    return object_context_ict29(objects, valid, times, hp, hv, np.zeros(hv.shape), targets,
                                mean=[0, 0, 0], std=[1, 1, 1], **kwargs)


def test_lost_anchor_does_not_shift_other_objects_or_interpolate_through_loss():
    objects = np.tile(np.eye(4), (3, 2, 1, 1))
    objects[:, 0, 0, 3] = 1
    objects[:, 1, 0, 3] = 2
    valid = np.ones((3, 2), bool)
    valid[1, 0] = False
    out = context(objects, valid, [0, .1, .2], [0, .05, .1, .15, .2], static_camera=True)
    np.testing.assert_array_equal(out['mask29'][:, 2], [True, False, False, False, True])
    assert out['mask29'][:, 3].all()
    assert not out['mask29'][:, 0].any()
    np.testing.assert_allclose(out['ict29'][:, 3, 0], 4)
    np.testing.assert_allclose(out['ict29'][:, 3, 1], 2)
    np.testing.assert_allclose(out['ict29'][2, 2], 0)
    # The second hand relative to object 1 is [-1.9, .2, 1].
    np.testing.assert_allclose(out['ict29'][:, 3, 19:22], np.tile([-1.9, .2, 1], (5, 1)), atol=1e-6)


def test_explicit_camera_transform_changes_absolute_object_pose_before_resampling():
    objects = np.tile(np.eye(4), (2, 1, 1, 1))
    objects[:, 0, 0, 3] = [1, .7]
    cams = np.tile(np.eye(4), (2, 1, 1))
    cams[1, 0, 3] = .3
    out = context(objects, np.ones((2, 1), bool), [0, .1], [0, .05, .1], camera_to_reference=cams)
    np.testing.assert_allclose(out['object_pose_reference'][:, 0, 0, 3], 1)
    np.testing.assert_allclose(out['ict29'][0, 2, 4:10], [1, 0, 0, 1, 0, 0])


def test_missing_reference_or_nonmonotonic_timeline_is_rejected():
    objects = np.tile(np.eye(4), (2, 1, 1, 1))
    with pytest.raises(ValueError, match='camera transforms'):
        context(objects, np.ones((2, 1), bool), [0, .1])
    with pytest.raises(ValueError, match='Native timestamps'):
        context(objects, np.ones((2, 1), bool), [.1, 0], static_camera=True)


def rgbd_fixture(tmp_path):
    video = tmp_path / 'source.mp4'
    video.write_bytes(b'identity-test-only; not a real video')
    np.save(tmp_path / 'depth.npy', np.ones((4, 4), np.uint16) * 1000)
    data = dict(schema='p2p-rgbd-v1', depth_source='sensor', depth_aligned_to_rgb=True,
                intrinsics_calibrated=True, intrinsics=[[100, 0, 2], [0, 100, 2], [0, 0, 1]],
                timestamps_s=[0, .1], depth_units_per_meter=1000,
                depth_files=['depth.npy', 'depth.npy'],
                rgb_video_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    path = tmp_path / 'rgbd.json'
    path.write_text(json.dumps(data))
    return data, path, video


def test_manifest_checks_identity_and_preserves_raw_depth_units(tmp_path):
    data, path, video = rgbd_fixture(tmp_path)
    out = load_rgbd_manifest(path, video)
    assert out['depth_units_per_meter'] == 1000
    assert out['depth_files'][0] == (tmp_path / 'depth.npy').resolve()
    video.write_bytes(b'different clip')
    with pytest.raises(ValueError, match='identify'):
        load_rgbd_manifest(path, video)


@pytest.mark.parametrize('key,value', [('depth_source', 'monocular_prediction'),
    ('depth_aligned_to_rgb', False), ('intrinsics_calibrated', False),
    ('depth_units_per_meter', 0), ('timestamps_s', [0, 0]), ('depth_files', ['missing.png'])])
def test_invalid_rgbd_metadata_is_not_silently_accepted(tmp_path, key, value):
    data, path, video = rgbd_fixture(tmp_path)
    data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_rgbd_manifest(path, video)


def test_auto_target_prefers_hand_adjacent_candidate_without_object_names():
    joints = np.tile([0., 0., 1.], (2, 21, 1))
    joints[0, [4, 8], 0] = .15
    K = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1.]])
    target = np.zeros((100, 100), bool)
    target[46:56, 66:77] = True
    remote = np.zeros_like(target)
    remote[10:20, 10:20] = True
    hand_mask = np.zeros_like(target)
    hand_mask[40:60, 40:60] = True
    candidates = [dict(segmentation=m, predicted_iou=.95) for m in (remote, hand_mask, target)]
    mask, report = select_interaction_mask(candidates, joints, [True, False], K)
    np.testing.assert_array_equal(mask, target)
    assert not report['manual_clicks_used'] and not report['object_names_supplied']
    with pytest.raises(ValueError, match='No observed hand'):
        select_interaction_mask(candidates, joints, [False, False], K)
