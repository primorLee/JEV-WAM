import numpy as np
import pytest
from ego_bridge.reviv_frontend import convert_hand, decode_camera9, complete_ict29
from ego_bridge.schema import rotation6d


def hand():
    x=np.zeros((60,21,3),np.float64)
    # Explicit MANO fixture independent of the adapter's index tuple.
    x[:,0]=[0,-.08,1]
    x[:,14]=[-.04,0,1]
    x[:,16]=[-.02,.08,1]
    x[:,1]=[.04,0,1]
    x[:,17]=[.02,.08,1]
    return x


def test_mano_mapping_and_no_endpoint_extrapolation():
    out=convert_hand(hand())
    assert len(out['timestamps_s'])==40
    assert out['timestamps_s'][-1]==1.95
    np.testing.assert_allclose(out['hand_pose_camera'][:,:3,3],np.tile([0,.08,1],(40,1)))
    np.testing.assert_allclose(out['hand_pose_camera'][:,:3,:3],np.tile(np.eye(3),(40,1,1)))
    np.testing.assert_allclose(out['aperture_m'],.04)
    assert 'hand_pose_reference' not in out
    assert 'ict29' not in out


def test_camera_motion_compensated_before_sampling():
    x=hand()
    cams=np.tile(np.eye(4),(60,1,1))
    cams[:,0,3]=np.arange(60)/30*.1
    x[:,:,0]-=cams[:,0,3,None]
    out=convert_hand(x,camera_to_world=cams)
    np.testing.assert_allclose(out['hand_pose_reference'][:,:3,3],np.tile([0,.08,1],(40,1)),atol=1e-12)
    assert out['hand_pose_camera'][-1,0,3]<-.19


def test_camera9_is_not_ict_rotation6_order():
    angle=.4
    r=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    packed=np.r_[r[:,0],r[:,1],[1,2,3]][None]
    out=decode_camera9(packed)
    np.testing.assert_allclose(out[0,:3,:3],r)
    np.testing.assert_allclose(out[0,:3,3],[1,2,3])
    assert not np.allclose(packed[0,:6],rotation6d(r))


def test_degenerate_or_missing_geometry_is_invalid():
    x=hand();x[3]=np.nan;x[12]=[0,0,0]
    out=convert_hand(x)
    assert not out['geometry_valid'][2]
    assert not out['geometry_valid'][8]
    assert np.isnan(out['grasp_proxy'][2])


def test_full_ict_requires_real_objects_and_fixed_frame():
    out=convert_hand(hand())
    objects=np.tile(np.eye(4),(40,1,1,1))
    with pytest.raises(ValueError,match='Fixed reference'):
        complete_ict29(out,objects,side='right',mean=np.zeros(3),std=np.ones(3))
    out=convert_hand(hand(),static_camera=True)
    with pytest.raises(ValueError,match='requires aligned object'):
        complete_ict29(out,objects[:,:0],side='right',mean=np.zeros(3),std=np.ones(3))
    tokens,mask=complete_ict29(out,objects,side='right',mean=np.zeros(3),std=np.ones(3))
    assert tokens.shape==(40,8,29)
    assert mask[:,1:3].all() and not mask[:,0].any()
    np.testing.assert_allclose(tokens[0,1,1:4],[0,.08,1])
    np.testing.assert_allclose(tokens[0,1,4:10],[1,0,0,1,0,0])
    np.testing.assert_array_equal(tokens[:,:,10:19],0)
    np.testing.assert_allclose(tokens[0,2,19:22],[0,.08,1])
