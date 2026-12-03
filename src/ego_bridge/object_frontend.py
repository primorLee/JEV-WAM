"""RGB-only rigid-object geometry. All depths/scales are model estimates.

Object semantic axes follow HumanEgo preprocess/OrientAnything.py:
R = Rz(roll) @ Rx(elevation) @ Ry(azimuth). Camera is OpenCV x-right,
y-down, z-forward. Origin is the initial visible-surface centroid, not CAD COM.
"""
from __future__ import annotations
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .schema import validate_pose


def orientation_from_angles(azimuth, elevation, roll):
    az, el, ro = np.radians([azimuth, elevation, roll])
    ry = np.array([[np.cos(az),0,np.sin(az)],[0,1,0],[-np.sin(az),0,np.cos(az)]])
    rx = np.array([[1,0,0],[0,np.cos(el),-np.sin(el)],[0,np.sin(el),np.cos(el)]])
    rz = np.array([[np.cos(ro),-np.sin(ro),0],[np.sin(ro),np.cos(ro),0],[0,0,1]])
    return rz @ rx @ ry


def project(points, intrinsics):
    p = np.asarray(points) @ np.asarray(intrinsics).T
    return p[..., :2] / p[..., 2:3]


def lift_pixels(pixels, depth, intrinsics):
    p = np.asarray(pixels, np.float64)
    h, w = depth.shape
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError('Expected finite pixel coordinates [N,2]')
    if np.any(p[:,0]<0) or np.any(p[:,0]>w-1) or np.any(p[:,1]<0) or np.any(p[:,1]>h-1):
        raise ValueError('Pixel is outside depth image')
    z = cv2.remap(np.asarray(depth,np.float32),p[:,0].astype(np.float32)[:,None],
        p[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel()
    if not np.isfinite(z).all() or np.any(z<=0): raise ValueError('Invalid RGB depth estimate')
    rays = np.c_[p,np.ones(len(p))] @ np.linalg.inv(intrinsics).T
    return rays*z[:,None]


def estimate_scale(depth, joints, valid, intrinsics):
    """Robust global scale from projected HaWoR hand joints to image depth.

    This aligns model estimates; it is NOT a metric calibration. A joint is
    inside the hand rather than exactly on its visible surface, causing bias.
    """
    ratios=[]
    for hand,ok in zip(joints,valid):
        if not ok: continue
        pts = hand[[0,1,2,3,4,5,6,7,8]]
        uv = project(pts,intrinsics)
        inside = (uv[:,0]>=3)&(uv[:,0]<depth.shape[1]-3)&(uv[:,1]>=3)&(uv[:,1]<depth.shape[0]-3)&(pts[:,2]>0)
        for q,z in zip(uv[inside],pts[inside,2]):
            x,y=np.rint(q).astype(int)
            d=np.median(depth[y-2:y+3,x-2:x+3])
            if np.isfinite(d) and d>0:ratios.append(float(z/d))
    if len(ratios)<6: raise ValueError('Insufficient hand-depth overlap to estimate scale')
    ratios=np.array(ratios); scale=float(np.median(ratios))
    mad=float(np.median(np.abs(ratios-scale))/scale)
    if not .05<scale<20 or mad>.35:raise ValueError('Hand/depth scale estimates disagree')
    return scale, {'scale_to_hawor':scale,'relative_median_absolute_deviation':mad,
                   'correspondences':len(ratios),'metric_calibrated':False}


def hand_exclusion(joints, valid, shape, intrinsics, pad=14):
    mask=np.zeros(shape,np.uint8)
    for hand,ok in zip(joints,valid):
        if not ok:continue
        uv=project(hand,intrinsics)
        if not np.isfinite(uv).all():continue
        hull=cv2.convexHull(np.rint(uv).astype(np.int32))
        cv2.fillConvexPoly(mask,hull,255)
        # Extend the palm-to-wrist direction to exclude the visible forearm.
        wrist=uv[0]; palm=np.mean(uv[[5,9,13,17]],axis=0)
        v=wrist-palm; n=np.linalg.norm(v)
        if n>1:cv2.line(mask,tuple(np.rint(wrist).astype(int)),tuple(np.rint(wrist+v/n*400).astype(int)),255,90)
    return cv2.dilate(mask,np.ones((pad*2+1,pad*2+1),np.uint8))>0


def fit_pose(points3d, points2d, intrinsics, *, threshold_px=4.0):
    p=np.ascontiguousarray(points3d,np.float64);q=np.ascontiguousarray(points2d,np.float64)
    if len(p)<8:return None, {'inliers':0,'reason':'too_few_points'}
    cv2.setRNGSeed(20261007)
    ok,rv,tv,idx=cv2.solvePnPRansac(p,q,intrinsics,None,iterationsCount=300,
        reprojectionError=threshold_px,confidence=.999,flags=cv2.SOLVEPNP_AP3P)
    if not ok or idx is None or len(idx)<8:return None, {'inliers':0,'reason':'ransac_failed'}
    idx=idx.ravel()
    rv,tv=cv2.solvePnPRefineLM(p[idx],q[idx],intrinsics,None,rv,tv)
    pose=np.eye(4);pose[:3,:3]=cv2.Rodrigues(rv)[0];pose[:3,3]=tv.ravel()
    moved=p @ pose[:3,:3].T+pose[:3,3]
    residual=np.linalg.norm(project(moved[idx],intrinsics)-q[idx],axis=1)
    positive=float(np.mean(moved[idx,2]>0))
    stats={'inliers':len(idx),'observed_points':len(p),'inlier_fraction':len(idx)/len(p),
           'median_reprojection_px':float(np.median(residual)),
           'p95_reprojection_px':float(np.percentile(residual,95))}
    if positive<1 or stats['median_reprojection_px']>threshold_px or len(idx)/len(p)<.35:
        return None,dict(stats,reason='geometric_quality_gate')
    validate_pose(pose)
    return pose,stats


def track_rigid(frames, seed_mask, depth, intrinsics, exclusion_masks=None):
    """KLT forward/backward tracks + robust 3D-to-2D pose; no identity fallback."""
    gray=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
    seeds=cv2.goodFeaturesToTrack(gray[0],maxCorners=600,qualityLevel=.004,minDistance=7,
        mask=np.asarray(seed_mask,np.uint8)*255,blockSize=5)
    if seeds is None or len(seeds)<8: raise ValueError('Too few textured points in seed region')
    seeds=seeds[:,0].astype(np.float32)
    xyz=lift_pixels(seeds,depth,intrinsics)
    tracks=np.full((len(frames),len(seeds),2),np.nan,np.float32)
    visibility=np.zeros((len(frames),len(seeds)),bool)
    tracks[0]=seeds;visibility[0]=True
    poses=np.full((len(frames),4,4),np.nan);poses[0]=np.eye(4)
    reports=[{'inliers':len(seeds),'median_reprojection_px':0.,'reference_definition':True}]
    alive=np.ones(len(seeds),bool);last=seeds.copy()
    h,w=gray[0].shape
    for t in range(1,len(frames)):
        indices=np.flatnonzero(alive)
        if len(indices)<8:reports.append({'inliers':0,'reason':'tracks_exhausted'});continue
        prev=last[indices,None]
        nxt,st,_=cv2.calcOpticalFlowPyrLK(gray[t-1],gray[t],prev,None,winSize=(25,25),maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01))
        back,sb,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[t-1],nxt,None,winSize=(25,25),maxLevel=4)
        good=st.ravel().astype(bool)&sb.ravel().astype(bool)&(np.linalg.norm(back[:,0]-prev[:,0],axis=1)<1.5)
        xy=nxt[:,0];good&=(xy[:,0]>=2)&(xy[:,0]<w-2)&(xy[:,1]>=2)&(xy[:,1]<h-2)&np.isfinite(xy).all(1)
        if exclusion_masks is not None:
            q=np.rint(np.nan_to_num(xy)).astype(int);q[:,0]=q[:,0].clip(0,w-1);q[:,1]=q[:,1].clip(0,h-1)
            good &= ~exclusion_masks[t][q[:,1],q[:,0]]
        alive[indices[~good]]=False
        ids=indices[good];last[ids]=xy[good]
        tracks[t,ids]=last[ids];visibility[t,ids]=True
        pose,stats=fit_pose(xyz[ids],last[ids],intrinsics)
        if pose is not None:poses[t]=pose
        reports.append(stats)
    return {'transforms':poses,'valid':np.isfinite(poses).all((1,2)),
            'tracks':tracks,'visibility':visibility,'seed_points3d':xyz},reports


def resample_poses(poses, valid, source_times, target_times):
    """Translation lerp and SO(3) slerp, without bridging invalid endpoints."""
    poses=np.asarray(poses); valid=np.asarray(valid,bool); ts=np.asarray(source_times)
    out=np.full((len(target_times),4,4),np.nan)
    for i,t in enumerate(target_times):
        if t<ts[0]-1e-9 or t>ts[-1]+1e-9:continue
        hi=min(np.searchsorted(ts,t),len(ts)-1)
        if abs(ts[hi]-t)<1e-8:
            if valid[hi]:out[i]=poses[hi]
            continue
        lo=hi-1
        if lo<0 or not(valid[lo] and valid[hi]):continue
        u=(t-ts[lo])/(ts[hi]-ts[lo])
        out[i]=np.eye(4)
        out[i,:3,3]=(1-u)*poses[lo,:3,3]+u*poses[hi,:3,3]
        out[i,:3,:3]=Slerp(ts[[lo,hi]],Rotation.from_matrix(poses[[lo,hi],:3,:3]))([t]).as_matrix()[0]
    return out,np.isfinite(out).all((1,2))


def poses_from_tracks(tracks, visibility, depth, intrinsics, exclusion_masks=None):
    tracks=np.asarray(tracks); visibility=np.asarray(visibility,bool).copy()
    xyz=lift_pixels(tracks[0],depth,intrinsics)
    poses=np.full((len(tracks),4,4),np.nan);reports=[]
    h,w=depth.shape
    for i,uv in enumerate(tracks):
        visibility[i] &= np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        if exclusion_masks is not None:
            q=np.rint(np.nan_to_num(uv)).astype(int);q[:,0]=q[:,0].clip(0,w-1);q[:,1]=q[:,1].clip(0,h-1)
            visibility[i] &= ~exclusion_masks[i][q[:,1],q[:,0]]
        if i==0:
            poses[i]=np.eye(4);reports.append({'inliers':int(visibility[i].sum()),'median_reprojection_px':0.,'reference_definition':True})
        else:
            v=visibility[i];pose,report=fit_pose(xyz[v],uv[v],intrinsics)
            if pose is not None:poses[i]=pose
            reports.append(report)
    return dict(transforms=poses,valid=np.isfinite(poses).all((1,2)),tracks=tracks,
                visibility=visibility,seed_points3d=xyz),reports
