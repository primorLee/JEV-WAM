"""Human-hand demonstration -> EGO: HaWoR hands plus an optional object frontend.

Hands: HaWoR (camera-space OpenPose21) -> per-hand 20 Hz virtual-gripper poses
and openings (tools/convert_hawor_hand.py). Objects (optional): Point2Pose on
calibrated aligned RGB-D (default), or the RGB-only pipeline (Grounding DINO,
SAM, Depth Anything V2, Orient Anything V2, CoTracker3) with --object-backend
rgb_legacy. Each upstream network runs in its own environment.
"""
from pathlib import Path
import argparse,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--intrinsics',type=Path,help='Optional 3x3 camera matrix at input image resolution')
    p.add_argument('--config',type=Path,default=ROOT/'configs/human_demo_frontend.json')
    p.add_argument('--object-backend',choices=['point2pose','rgb_legacy'],help='Defaults to the backend in --config')
    p.add_argument('--rgbd-manifest',type=Path,help='Calibrated aligned RGB-D manifest for Point2Pose')
    p.add_argument('--p2p-python',default=sys.executable,help='Python in the separate Point2Pose environment')
    p.add_argument('--hands',type=Path,help='Reuse existing HaWoR predictions.npz, with receipt.json next to it')
    p.add_argument('--object-text',help='RGB-only object pipeline only; not used by Point2Pose')
    p.add_argument('--normalization',type=Path,help='RoboTwin bimanual manifest or shared mean/std JSON')
    p.add_argument('--hand-python',default=sys.executable,help='Python in the separate HaWoR environment')
    p.add_argument('--hand-models',type=Path,help='Hand-network weights (default: $EGO_MODELS_DIR/hand_frontends)')
    p.add_argument('--static-camera',action='store_true',help='Declare fixed camera for object reconstruction')
    a=p.parse_args();cfg=json.loads(a.config.read_text(encoding='utf-8'))
    if cfg['backend']!='hawor':p.error('Only the HaWoR backend is enabled in this entry point')
    backend=a.object_backend or cfg['object_completion']['backend']
    if (a.object_text or a.rgbd_manifest) and not a.normalization:
        p.error('Object ICT29 requires existing training normalization')
    if backend=='point2pose' and a.object_text:
        p.error('Point2Pose uses --rgbd-manifest and automatic initialization, not --object-text; use --object-backend rgb_legacy for the RGB-only object pipeline')
    if backend=='rgb_legacy' and a.rgbd_manifest:p.error('RGB-D manifests belong to the Point2Pose backend')
    if a.rgbd_manifest:
        import numpy as np
        sys.path.insert(0,str(ROOT/'src'))
        from ego_bridge.point2pose_frontend import load_rgbd_manifest
        rgbd=load_rgbd_manifest(a.rgbd_manifest,a.video)
        if a.static_camera and rgbd['camera_to_reference'] is not None:
            p.error('Choose --static-camera OR camera poses in the RGB-D manifest')
        if not a.static_camera and rgbd['camera_to_reference'] is None:
            p.error('ICT export needs --static-camera or camera poses in the RGB-D manifest')
        if a.intrinsics and not np.allclose(np.load(a.intrinsics,allow_pickle=False),rgbd['intrinsics'],atol=1e-6,rtol=0):
            p.error('HaWoR and P2P intrinsics must match')
        a.output.mkdir(parents=True,exist_ok=True)
        a.intrinsics=a.output.resolve()/'calibrated_intrinsics.npy'
        np.save(a.intrinsics,rgbd['intrinsics'])
        checkdir=a.output.resolve()/'point2pose_preflight'
        subprocess.run([a.p2p_python,str(ROOT/'tools/infer_point2pose.py'),'--preflight','--output',str(checkdir)],check=True)
        check=json.loads((checkdir/'preflight.json').read_text(encoding='utf-8'))
        if check['missing_packages'] or check['missing_weights'] or not check['upstream_matches']:
            p.error('Point2Pose environment is incomplete; see point2pose_preflight/preflight.json. No hand inference was started.')
    native=a.hands.resolve().parent if a.hands else a.output.resolve()/'native'
    predictions=a.hands.resolve() if a.hands else native/'predictions.npz'
    if not a.hands:
        cmd=[a.hand_python,str(ROOT/'tools/run_hand_frontend.py'),'hawor',
             '--video',str(a.video.resolve()),'--output-dir',str(native)]
        if a.intrinsics:cmd.extend(['--intrinsics',str(a.intrinsics.resolve())])
        if a.hand_models:cmd.extend(['--models',str(a.hand_models.resolve())])
        subprocess.run(cmd,check=True)
    for side in ['left','right']:
        subprocess.run([sys.executable,str(ROOT/'tools/convert_hawor_hand.py'),
            '--predictions',str(predictions),'--side',side,'--config',str(a.config.resolve()),
            '--output',str(a.output.resolve()/f'{side}_gripper20hz.npz')],check=True)
    if backend=='point2pose' and a.rgbd_manifest:
        cmd=[a.p2p_python,str(ROOT/'tools/infer_point2pose.py'),
             '--video',str(a.video.resolve()),'--rgbd-manifest',str(a.rgbd_manifest.resolve()),
             '--hands',str(predictions),'--normalization',str(a.normalization.resolve()),
             '--output',str(a.output.resolve()/'object_context_point2pose')]
        if a.static_camera:cmd.append('--static-camera')
        subprocess.run(cmd,check=True)
    elif backend=='rgb_legacy' and a.object_text:
        context=a.output.resolve()/'object_context';estimates=context/'native'
        subprocess.run([sys.executable,str(ROOT/'tools/infer_object_frontend.py'),
            '--video',str(a.video.resolve()),'--object-text',a.object_text,'--output',str(estimates)],check=True)
        common=[sys.executable,str(ROOT/'tools/complete_hawor_objects.py'),
            '--video',str(a.video.resolve()),'--hands',str(predictions),
            '--object-estimates',str(estimates),'--normalization',str(a.normalization.resolve())]
        if a.static_camera:common.append('--static-camera')
        bootstrap=context/'bootstrap_klt'
        subprocess.run([*common,'--output',str(bootstrap)],check=True)
        subprocess.run([sys.executable,str(ROOT/'tools/track_objects_cotracker.py'),
            '--video',str(a.video.resolve()),'--seeds',str(bootstrap/'object_pose_native.npz'),
            '--output',str(estimates/'cotracker3.npz')],check=True)
        subprocess.run([*common,'--tracks',str(estimates/'cotracker3.npz'),'--output',str(context)],check=True)
if __name__=='__main__':main()
