"""Run official ReViV RGB-only hand and camera inference on one video.

Calls the unmodified upstream ``demo_hand.py`` and ``demo_infer.py --targets tok_cam``
from a ReViV checkout, in ReViV's own Python environment. Convert the outputs to
EGO with tools/convert_reviv_hand.py. ReViV weights carry a non-commercial
research license; keep the upstream LICENSE_WEIGHTS next to the checkpoints.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ego_bridge.paths import models_dir,third_party_dir


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=third_party_dir()/'reviv4d',
                        help='ReViV checkout (default: $EGO_THIRD_PARTY_DIR/reviv4d)')
    parser.add_argument('--python',default=sys.executable,help='Python of the ReViV environment')
    parser.add_argument('--ckpt-root',type=Path,default=models_dir()/'reviv_500b',
                        help='ReViV checkpoints and normalization statistics (default: $EGO_MODELS_DIR/reviv_500b)')
    parser.add_argument('--cosmos-dir',type=Path,default=models_dir()/'reviv_cosmos_dv4x8x8',
                        help='Cosmos DV4x8x8 tokenizer (default: $EGO_MODELS_DIR/reviv_cosmos_dv4x8x8)')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--timeout',type=float,default=1800)
    args=parser.parse_args()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    report={'started_unix':time.time(),'input':str(args.video.resolve()),
            'input_modalities':['RGB'],'gt_hand_labels_used':False,'commands':[]}
    env=dict(os.environ,PYTHONUNBUFFERED='1',NO_ALBUMENTATIONS_UPDATE='1',TOKENIZERS_PARALLELISM='false')
    common=['--video',str(args.video.resolve()),'--ckpt_root',str(args.ckpt_root.resolve()),
            '--cosmos_dir',str(args.cosmos_dir.resolve()),'--output_dir',str(output),'--seed',str(args.seed)]
    status=output/'status.json'
    for stage,script,extra in [('hands','demo_hand.py',[]),('camera','demo_infer.py',['--targets','tok_cam'])]:
        command=[args.python,script,*common,*extra]
        report.update(stage=stage,updated_unix=time.time())
        status.write_text(json.dumps(report,indent=2))
        started=time.monotonic()
        subprocess.run(command,cwd=args.repo.resolve(),env=env,check=True,timeout=args.timeout)
        report['commands'].append({'command':command,'wall_seconds_including_model_load':time.monotonic()-started})
    report.update(stage='completed',finished_unix=time.time())
    status.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
