"""Join HaWoR, RGB object estimates and background camera motion into ICT29.

This is an estimated human-demonstration context, NEVER robot action ground
truth. It writes inspection artifacts only; it does not edit training manifests.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ego_bridge.object_frontend import (orientation_from_angles, lift_pixels, estimate_scale,
    hand_exclusion, track_rigid, resample_poses, poses_from_tracks)
from ego_bridge.hawor_frontend import convert_hand
from ego_bridge.schema import build_ict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--hands',type=Path,required=True)
    p.add_argument('--object-estimates',type=Path,required=True)
    p.add_argument('--normalization',type=Path,required=True)
    p.add_argument('--tracks',type=Path,help='Official CoTracker3 tracks in source RGB pixels')
    p.add_argument('--static-camera',action='store_true',help='Explicit declaration that the recording camera is fixed')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    d=np.load(a.hands,allow_pickle=False);K=d['intrinsics'];ts=d['timestamps_s']
    source_sha=hashlib.sha256(a.video.read_bytes()).hexdigest()
    hand_receipt=a.hands.parent/'receipt.json'
    if hand_receipt.exists() and json.loads(hand_receipt.read_text()).get('video_sha256')!=source_sha:
        raise ValueError('Hand predictions came from another RGB video')
    identity=a.object_estimates/'input_identity.json'
    if identity.exists() and json.loads(identity.read_text())['video_sha256']!=source_sha:
        raise ValueError('Object estimates came from another RGB video')
    cap=cv2.VideoCapture(str(a.video));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        frames.append(f)
    cap.release()
    if len(frames)!=len(ts) or not np.allclose(np.arange(len(frames))/fps,ts,atol=1e-5):
        raise ValueError('RGB/hand timestamps or frame counts disagree')
    stats=json.loads(a.normalization.read_text());stats=stats.get('normalization',stats)
    depth=np.load(a.object_estimates/'depth.npy',allow_pickle=False)
    mask=cv2.imread(str(a.object_estimates/'mask.png'),0)>0
    if depth.shape!=frames[0].shape[:2] or mask.shape!=depth.shape:raise ValueError('Depth/mask/RGB shape mismatch')
    hv=d['valid']&(d['detector_scores']>0)
    scale,scale_report=estimate_scale(depth,d['joints_camera'][0],hv[0],K)
    depth=depth*scale
    exclusions=np.array([hand_exclusion(j,v,depth.shape,K) for j,v in zip(d['joints_camera'],hv)])
    object_seed=cv2.erode(mask.astype(np.uint8),np.ones((11,11),np.uint8)).astype(bool)&~exclusions[0]
    background_seed=~cv2.dilate(mask.astype(np.uint8),np.ones((61,61),np.uint8)).astype(bool)&~exclusions[0]
    # Border pixels and hands cannot define a rigid object or static background.
    for s in [object_seed,background_seed]:s[:8]=False;s[-8:]=False;s[:,:8]=False;s[:,-8:]=False
    if a.tracks:
        tracks=np.load(a.tracks,allow_pickle=False)
        if not np.allclose(tracks['timestamps_s'],ts):raise ValueError('CoTracker/HaWoR timestamps disagree')
        ob,oq=poses_from_tracks(tracks['object_tracks'],tracks['object_visibility'],depth,K,exclusions)
        bg,bq=poses_from_tracks(tracks['background_tracks'],tracks['background_visibility'],depth,K,exclusions) if not a.static_camera else (None,None)
    else:
        ob,oq=track_rigid(frames,object_seed,depth,K,exclusions)
        bg,bq=track_rigid(frames,background_seed,depth,K,exclusions) if not a.static_camera else (None,None)
    if a.static_camera:
        bg={'transforms':np.repeat(np.eye(4)[None],len(frames),axis=0),
            'valid':np.ones(len(frames),bool),'tracks':np.empty((len(frames),0,2)),
            'visibility':np.empty((len(frames),0),bool)}
        bq=[{'declared_static_camera':True} for _ in frames]
    yy,xx=np.nonzero(object_seed)
    pts=lift_pixels(np.c_[xx,yy][::8],depth,K)
    center=np.mean(pts,axis=0)
    angles=json.loads((a.object_estimates/'orientation.json').read_text())['azimuth_elevation_roll_deg']
    initial=np.eye(4);initial[:3,:3]=orientation_from_angles(*angles);initial[:3,3]=center
    ocam=ob['transforms']@initial
    camera=np.full_like(bg['transforms'],np.nan)
    camera[bg['valid']]=np.linalg.inv(bg['transforms'][bg['valid']])
    oref=camera@ocam
    # Save frame-aligned quantities and their masks; no camera identity fallback.
    native=dict(timestamps_s=ts,object_pose_camera=ocam,object_pose_reference=oref,
        camera_to_reference=camera,object_valid=ob['valid'],camera_valid=bg['valid'],
        object_tracks=ob['tracks'],object_visibility=ob['visibility'],
        background_tracks=bg['tracks'],background_visibility=bg['visibility'],
        initial_object_pose=initial,intrinsics=K,depth_scale=np.array(scale))
    np.savez_compressed(a.output/'object_pose_native.npz',**native)
    times=ts[0]+np.arange(int(np.floor((ts[-1]-ts[0])*20+1e-8))+1)/20
    obj20,ov20=resample_poses(oref,ob['valid']&bg['valid'],ts,times)
    cam20,cv20=resample_poses(camera,bg['valid'],ts,times)
    hposes=[];hvalid=[];grasps=[]
    for side in range(2):
        geometry=convert_hand(d['joints_camera'][:,side],hv[:,side],ts,target_fps=20)
        hposes.append(cam20@geometry['hand_pose_camera'])
        hvalid.append(cv20&geometry['geometry_valid'])
        grasps.append(geometry['grasp_proxy'])
    hposes=np.stack(hposes,1);hvalid=np.stack(hvalid,1);grasps=np.stack(grasps,1)
    ict=np.zeros((len(times),8,29),np.float32);valid=np.zeros((len(times),8),bool)
    relative=np.full((len(times),2,4,4),np.nan)
    for i in range(len(times)):
        if not cv20[i]:continue
        hands={name:{'T_hand_to_world':hposes[i,k],'grasp':grasps[i,k]}
               for k,name in enumerate(['left','right']) if hvalid[i,k]}
        objects={'obj0':{'T_obj_to_world':obj20[i]}} if ov20[i] else {}
        record={'metadata':{'world_transforms':{'cam0':np.eye(4)},'anchor_key':'obj0'},
                'entities':{'hands':hands,'objects':objects}}
        ict[i],valid[i]=build_ict(record,stats['mean'],stats['std'],single_hand=False)
        for k in range(2):
            if ov20[i] and hvalid[i,k]:relative[i,k]=np.linalg.inv(obj20[i])@hposes[i,k]
    np.savez_compressed(a.output/'human_context_ict29_20hz.npz',timestamps_s=times,ict29=ict,mask29=valid,
        object_pose_reference=obj20,object_valid=ov20,camera_to_reference=cam20,camera_valid=cv20,
        hand_pose_reference=hposes,hand_valid=hvalid,hand_in_object=relative,grasp_proxy=grasps)
    report=dict(source_video_sha256=source_sha,
        human_frontend='HaWoR',object=json.loads((a.object_estimates/'detection.json').read_text())['label'],input='RGB only',
        detector='Grounding DINO tiny',segmentation='SAM ViT-B',depth='Depth Anything V2 metric Hypersim small',
        orientation='Orient Anything V2; HumanEgo Rz(roll) Rx(elevation) Ry(azimuth)',
        tracking=('official CoTracker3' if a.tracks else 'OpenCV KLT forward-backward')+' + PnP RANSAC/LM; object and background fit separately',
        camera_motion='explicitly declared fixed camera' if a.static_camera else 'estimated from static-background tracks; preprocessing only',
        depth_scale=scale_report,object_origin='initial visible surface centroid, body-attached; not physical mass center',
        coordinate_frame='first optical camera; xyz right/down/forward; estimated metres',
        output_fps=20,native_frames=len(frames),output_frames=len(times),
        valid_object_native=int(ob['valid'].sum()),valid_camera_native=int(bg['valid'].sum()),
        complete_context_frames=int((valid[:,:3].all(1)).sum()),
        ict_shape=list(ict.shape),object_quality=oq,camera_quality=bq,
        normalization={k:stats[k] for k in ['mean','std']},
        metric_calibrated=False,accuracy_against_ground_truth_measured=False,
        training_manifest_modified=False,ready_for_automatic_training=False,
        limitations=['Hand/depth scale matching is estimated, not camera or metric calibration.',
            'Object origin and semantic axes require alignment with target dataset conventions before training.',
            'Rigid object body assumed; articulated parts and severe occlusions may invalidate tracks.'])
    (a.output/'receipt.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['object_quality','camera_quality']},indent=2))


if __name__=='__main__':main()
