import numpy as np
from scipy.spatial.transform import Rotation
from ego_bridge.object_frontend import fit_pose, project, resample_poses, orientation_from_angles


def test_pnp_recovers_motion_despite_pixel_outliers():
    rng=np.random.default_rng(7)
    xyz=rng.uniform([-.2,-.15,.6],[.2,.15,1.0],(150,3))
    K=np.array([[700.,0,320],[0,700,240],[0,0,1]])
    R=Rotation.from_rotvec([.04,-.06,.07]).as_matrix();t=np.array([.025,-.02,.03])
    uv=project(xyz@R.T+t,K)+rng.normal(0,.1,(150,2))
    uv[:30]+=rng.uniform(20,70,(30,2))
    estimate,stats=fit_pose(xyz,uv,K)
    assert estimate is not None and stats['inliers']>=115
    np.testing.assert_allclose(estimate[:3,:3],R,atol=.001)
    np.testing.assert_allclose(estimate[:3,3],t,atol=.001)


def test_moving_camera_cancels_from_hand_object_relation():
    cam=np.eye(4);cam[:3,:3]=Rotation.from_euler('xyz',[.2,-.4,.1]).as_matrix();cam[:3,3]=[.3,-.2,.1]
    hand=np.eye(4);hand[:3,3]=[.4,.1,.7]
    obj=np.eye(4);obj[:3,:3]=Rotation.from_euler('x',.4).as_matrix();obj[:3,3]=[.3,.2,.8]
    np.testing.assert_allclose(np.linalg.inv(cam@obj)@(cam@hand),np.linalg.inv(obj)@hand,atol=1e-12)


def test_resampling_never_bridges_invalid_pose():
    poses=np.repeat(np.eye(4)[None],3,axis=0);poses[1]=np.nan;poses[2,:3,3]=[1,0,0]
    out,mask=resample_poses(poses,[True,False,True],[0.,1.,2.],[0.,.5,1.,1.5,2.,2.1])
    assert mask.tolist()==[True,False,False,False,True,False]
    assert np.isnan(out[~mask]).all()


def test_rotation_interpolation_stays_on_so3():
    poses=np.repeat(np.eye(4)[None],2,axis=0)
    poses[1,:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
    out,mask=resample_poses(poses,[True,True],[0.,1.],[.5])
    assert mask[0]
    np.testing.assert_allclose(out[0,:3,:3],Rotation.from_euler('z',45,degrees=True).as_matrix(),atol=1e-12)


def test_orientation_matches_humanego_documented_rotation_order():
    expected=Rotation.from_euler('z',-17,degrees=True).as_matrix()@Rotation.from_euler('x',22,degrees=True).as_matrix()@Rotation.from_euler('y',35,degrees=True).as_matrix()
    np.testing.assert_allclose(orientation_from_angles(35,22,-17),expected,atol=1e-12)


def test_pnp_missing_points_has_no_identity_fallback():
    pose,report=fit_pose(np.zeros((3,3)),np.zeros((3,2)),np.eye(3))
    assert pose is None and report['reason']=='too_few_points'
