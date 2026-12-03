"""Freeze a denser, unique held-out selector panel; leave training unchanged."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ego_bridge.segment_conditioning import continuation_labels
from ego_bridge.task_partitions import VALIDATION_TASKS
from ego_bridge.training_runtime import file_sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--windows',type=Path,required=True)
    p.add_argument('--original-choices',type=Path,required=True)
    p.add_argument('--alignment-data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--segmentation',choices=['event','equal'],default='event')
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(args.manifest.read_text());rows={r['id']:r for r in manifest['episodes']}
    manifest_sha=file_sha256(args.manifest)
    original=[json.loads(s) for s in args.windows.read_text().splitlines()]
    kept=[r for r in original if r['split']=='train' or rows[r['query_id']]['episode_index']//550 in VALIDATION_TASKS]
    keys={(r['query_id'],r['query_frame']) for r in kept};added=0;rejections=[]
    for pair in manifest['pairs']:
        if pair['split']!='validation' or not pair.get('support_id'):continue
        a,b=rows[pair['support_id']],rows[pair['query_id']]
        if b['episode_index']//550 not in VALIDATION_TASKS:continue
        if a['episode_index']//550!=b['episode_index']//550:raise ValueError('Cross-task pair')
        arrays=[]
        for row in (a,b):
            if file_sha256(row['file'])!=row['sha256']:raise ValueError('Source geometry changed')
            with np.load(row['file'],allow_pickle=False) as f:arrays.append({k:f[k] for k in f.files})
        # Add the half-second offsets between the old one-second windows.
        # Every new record has a distinct causal B time; no duplicated rows.
        starts=[s+10 for s in pair['starts'] if s+10<b['frames'] and (b['id'],s+10) not in keys]
        try:labels=continuation_labels(a,b,*arrays,starts,segmentation=args.segmentation)
        except ValueError as exc:
            rejections.append(dict(query_id=b['id'],reason=str(exc)));continue
        for label in labels:
            key=(label['query_id'],label['query_frame'])
            if key in keys:raise ValueError('Duplicate validation query')
            label['manifest_sha256']=manifest_sha;kept.append(label);keys.add(key);added+=1
    combined=out/'expanded_windows.jsonl'
    combined.write_text(''.join(json.dumps(x)+'\n' for x in kept))
    subprocess.run([sys.executable,str(ROOT/'tools/build_jev_choices.py'),
        '--manifest',str(args.manifest),'--stage-windows',str(combined),
        '--alignment-data',str(args.alignment_data),'--output',str(out)],cwd=ROOT,check=True)
    if file_sha256(out/'train.jsonl')!=file_sha256(args.original_choices/'train.jsonl'):
        raise ValueError('Validation expansion altered the frozen training examples')
    validation=[json.loads(s) for s in (out/'validation.jsonl').read_text().splitlines()]
    old=[json.loads(s) for s in (args.original_choices/'validation.jsonl').read_text().splitlines()]
    unique={(r['provenance']['query_id'],r['provenance']['query_frame']) for r in validation}
    if len(unique)!=len(validation) or len(validation)<500:raise ValueError('Need at least 500 distinct held-out examples')
    if not {r['id'] for r in old}<={r['id'] for r in validation}:raise ValueError('Original validation examples were lost')
    if not {r['task_id'] for r in validation}<=set(VALIDATION_TASKS):raise ValueError('Unexpected validation task')
    jobs=json.loads((out/'image_jobs.json').read_text());old_images=(args.original_choices/'images_dataset').resolve()
    images=out/'images_dataset';images.mkdir(exist_ok=True)
    missing=[]
    for job in jobs:
        target=images/job['path'];source=old_images/job['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        if source.exists():
            if not target.exists():target.hardlink_to(source)
        else:missing.append(job)
    decode=out/'new_images';decode.mkdir(exist_ok=True)
    (decode/'image_jobs.json').write_text(json.dumps(missing)+'\n')
    (decode/'images_dataset').symlink_to(images,target_is_directory=True)
    for name in ('train.jsonl','validation.jsonl'):(decode/name).symlink_to(out/name)
    subprocess.run([sys.executable,str(ROOT/'tools/build_jev_alignment_data.py'),
        '--run-root',str(decode),'--materialize-images','--workers','8'],cwd=ROOT,check=True)
    receipt=dict(images_verified=len(jobs),train_sha256=file_sha256(out/'train.jsonl'),
        validation_sha256=file_sha256(out/'validation.jsonl'),validation_examples=len(validation),
        original_validation_examples=len(old),added_label_windows=added,
        validation_task_ids=list(VALIDATION_TASKS),test_task_ids_used=[],training_unchanged=True,
        query_times_unique=True,per_task=dict(Counter(r['task_id'] for r in validation)),
        expansion_rule='fixed half-second offset windows within existing held-out pairs; all original examples retained',
        segmentation=args.segmentation,source_manifest_sha256=manifest_sha,rejected_pairs=rejections)
    (out/'dataset_verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='rejected_pairs'}),flush=True)


if __name__=='__main__':main()
