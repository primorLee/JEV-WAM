"""Export masked HaWoR thumb/index geometry in the project's canonical axes."""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ego_bridge.hawor_frontend import convert_hand, complete_ict29, FIVE_POINT_INDICES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--side',choices=['left','right'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/human_demo_frontend.json')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--camera-to-world',type=Path)
    group.add_argument('--static-camera',action='store_true')
    p.add_argument('--objects-reference',type=Path)
    p.add_argument('--mean',type=float,nargs=3)
    p.add_argument('--std',type=float,nargs=3)
    a=p.parse_args();cfg=json.loads(a.config.read_text(encoding='utf-8'))
    if cfg['backend']!='hawor' or tuple(cfg['five_point_indices'])!=FIVE_POINT_INDICES:
        p.error('Configuration does not describe the verified HaWoR joint mapping')
    if a.objects_reference and (a.mean is None or a.std is None):
        p.error('ICT29 requires shared training --mean and --std')
    d=np.load(a.predictions,allow_pickle=False);side=0 if a.side=='left' else 1
    valid=d['valid'][:,side].copy()
    if cfg['require_detector_observation']:
        if 'detector_scores' not in d:p.error('Detector scores are required to mask unobserved frames')
        valid &= d['detector_scores'][:,side]>0
    camera=np.load(a.camera_to_world,allow_pickle=False) if a.camera_to_world else None
    data=convert_hand(d['joints_camera'][:,side],valid,d['timestamps_s'],target_fps=cfg['output_fps'],
        camera_to_world=camera,static_camera=a.static_camera,
        close_m=cfg['close_distance_m'],open_m=cfg['open_distance_m'])
    if a.objects_reference:
        data['ict29'],data['mask29']=complete_ict29(data,np.load(a.objects_reference,allow_pickle=False),
            side=a.side,mean=a.mean,std=a.std)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('wb') as f:np.savez_compressed(f,**data)
    report=dict(backend='HaWoR',side=a.side,source=str(a.predictions.resolve()),
        source_sha256=hashlib.sha256(a.predictions.read_bytes()).hexdigest(),
        five_point_indices=FIVE_POINT_INDICES,output_fps=cfg['output_fps'],
        frames=len(data['timestamps_s']),geometry_valid_frames=int(data['geometry_valid'].sum()),
        coordinate_frame='camera' if camera is None and not a.static_camera else 'camera_and_first_camera',
        metric_scale='monocular model estimate; uncalibrated',grasp='threshold proxy; not contact measurement',
        rotation6d='interleaved first two rotation columns, same as existing ICT29',
        full_ict29_exported='ict29' in data,world_reconstruction_run=False,
        fields={k:list(v.shape) for k,v in data.items()})
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))
if __name__=='__main__':main()
