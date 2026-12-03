"""Export ReViV hand predictions without fabricating object or camera labels."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'src'))
from ego_bridge.reviv_frontend import convert_hand, complete_ict29, FIVE_POINT_INDICES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--joints',type=Path,required=True)
    parser.add_argument('--side',choices=['left','right'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fps',type=float,default=20.0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--camera9',type=Path)
    group.add_argument('--camera-to-world',type=Path)
    group.add_argument('--static-camera',action='store_true')
    parser.add_argument('--objects-reference',type=Path,help='Separate object poses [T,N,4,4] at output fps in first-camera coordinates')
    parser.add_argument('--mean',type=float,nargs=3)
    parser.add_argument('--std',type=float,nargs=3)
    parser.add_argument('--close-m',type=float,default=.035)
    parser.add_argument('--open-m',type=float,default=.055)
    args=parser.parse_args()
    if '_gt_' in args.joints.name:
        parser.error('Ground-truth sidecars must not be passed off as ReViV predictions')
    if args.objects_reference is not None and (args.mean is None or args.std is None):
        parser.error('Full ICT29 requires shared training --mean and --std')
    load = lambda path: np.load(path,allow_pickle=False) if path else None
    data = convert_hand(load(args.joints),target_fps=args.fps,camera9=load(args.camera9),
        camera_to_world=load(args.camera_to_world),static_camera=args.static_camera,
        close_m=args.close_m,open_m=args.open_m)
    if args.objects_reference is not None:
        data['ict29'],data['mask29']=complete_ict29(data,load(args.objects_reference),side=args.side,mean=args.mean,std=args.std)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('wb') as f:
        np.savez_compressed(f,**data)
    report={'source':str(args.joints.resolve()),'source_sha256':hashlib.sha256(args.joints.read_bytes()).hexdigest(),
        'backend':'official ReViV','side':args.side,'native_fps':30,'output_fps':args.fps,
        'frames':len(data['timestamps_s']),'point_indices':FIVE_POINT_INDICES,
        'position_units':'metres (model estimate; metric accuracy unverified)',
        'camera_source':str(args.camera9 or args.camera_to_world or ('declared_static' if args.static_camera else 'unavailable')),
        'object_source':str(args.objects_reference) if args.objects_reference else 'unavailable',
        'full_ict29_exported':'ict29' in data,'geometry_valid_frames':int(data['geometry_valid'].sum()),
        'geometry_mask_is_not_visibility':True,'grasp_is_threshold_proxy':True,
        'grasp_close_distance_m':args.close_m,'grasp_open_distance_m':args.open_m,
        'fields':{k:list(v.shape) for k,v in data.items()}}
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
