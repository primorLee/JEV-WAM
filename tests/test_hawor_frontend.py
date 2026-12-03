import numpy as np
import pytest
from ego_bridge.hawor_frontend import convert_hand,complete_ict29

def fixture(n=8):
    # OpenPose labels chosen independently of the implementation's tuple.
    joints=np.zeros((n,21,3),np.float64)
    joints[:,0]=[0,-.08,1]
    joints[:,2]=[-.04,0,1]
    joints[:,4]=[-.02,.08,1]
    joints[:,5]=[.04,0,1]
    joints[:,8]=[.02,.08,1]
    return joints,np.ones(n,bool),np.arange(n)/20

def test_joint_order_and_existing_rotation_packing():
    out=convert_hand(*fixture())
    assert out['geometry_valid'].all()
    np.testing.assert_allclose(out['pose_grasp10_camera'],np.tile([0,.08,1,1,0,0,1,0,0,1],(8,1)),atol=1e-7)
    np.testing.assert_allclose(out['aperture_m'],.04)
    assert 'hand_pose_reference' not in out and 'ict29' not in out

def test_missing_detection_not_filled_or_allowed_to_poison_exact_neighbors():
    joints,valid,ts=fixture(5);ts=np.arange(5)/10;valid[1]=False
    out=convert_hand(joints,valid,ts)
    np.testing.assert_array_equal(out['geometry_valid'],[True,False,False,False,True,True,True,True,True])
    assert np.isnan(out['pose_grasp10_camera'][1:4]).all()

def test_camera_motion_removed_before_temporal_resampling():
    joints,valid,ts=fixture()
    cams=np.tile(np.eye(4),(len(ts),1,1));cams[:,0,3]=ts*.2
    joints[:,:,0]-=cams[:,0,3,None]
    out=convert_hand(joints,valid,ts,camera_to_world=cams)
    np.testing.assert_allclose(out['hand_pose_reference'][:,:3,3],np.tile([0,.08,1],(len(ts),1)),atol=1e-12)
    assert out['hand_pose_camera'][-1,0,3]<0

def test_absent_or_degenerate_hands_produce_masked_nan_geometry():
    joints,valid,ts=fixture();valid[:]=False
    out=convert_hand(joints,valid,ts)
    assert not out['geometry_valid'].any() and np.isnan(out['pose_grasp10_camera']).all()
    joints,valid,ts=fixture();joints[3,5]=joints[3,2]
    out=convert_hand(joints,valid,ts)
    assert not out['geometry_valid'][3]

def test_ict_requires_object_poses_and_reference_but_matches_current_schema():
    out=convert_hand(*fixture())
    objects=np.tile(np.eye(4),(8,1,1,1))
    with pytest.raises(ValueError,match='Fixed reference'):
        complete_ict29(out,objects,side='right',mean=np.zeros(3),std=np.ones(3))
    out=convert_hand(*fixture(),static_camera=True)
    tokens,mask=complete_ict29(out,objects,side='right',mean=np.zeros(3),std=np.ones(3))
    assert tokens.shape==(8,8,29) and mask[:,1:3].all()
    np.testing.assert_allclose(tokens[0,1,1:10],[0,.08,1,1,0,0,1,0,0],atol=1e-7)

def test_never_extrapolates_the_final_pose():
    joints,valid,ts=fixture(16);ts=np.arange(16)/8
    out=convert_hand(joints,valid,ts)
    assert len(out['timestamps_s'])==38 and out['timestamps_s'][-1]==1.85
