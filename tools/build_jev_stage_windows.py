"""Create the shared B query windows with offline next-segment labels.

For every independent same-task A/B pair, the event structure and motion of A
and B are aligned (DTW); each B window is labelled with the A segment to
imitate next. B futures are used only to create labels, never as model inputs.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ego_bridge.segment_conditioning import continuation_labels
from ego_bridge.task_partitions import verify_training_roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--segmentation', choices=['event', 'equal'], default='event')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    verify_training_roles(data['episodes'])
    rows = {row['id']: row for row in data['episodes']}
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    @lru_cache(maxsize=256)
    def geometry(uid):
        raw = Path(rows[uid]['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != rows[uid]['sha256']:
            raise ValueError('Geometry identity changed: '+uid)
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            return {key: arrays[key] for key in arrays.files}
    def make(pair):
        a, b = rows[pair['support_id']], rows[pair['query_id']]
        try:
            labels = continuation_labels(a, b, geometry(a['id']), geometry(b['id']),
                                         pair['starts'], segmentation=args.segmentation)
            for label in labels:
                label['manifest_sha256'] = manifest_sha
            return labels, None
        except ValueError as exc:
            return [], dict(query_id=b['id'], support_id=a['id'], split=b['split'], reason=str(exc))
    pairs = [pair for pair in data['pairs'] if pair['support_id'] is not None
             and pair['split'] in ('train', 'validation')]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.writing')
    rejections, counts, tasks, processed = [], Counter(), Counter(), 0
    with temporary.open('w') as output, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for labels, rejected in pool.map(make, pairs):
            processed += 1
            if rejected:
                rejections.append(rejected)
            for label in labels:
                output.write(json.dumps(label)+'\n')
                counts[label['split']] += 1
                tasks[(label['split'], rows[label['query_id']]['episode_index']//550)] += 1
            if processed % 100 == 0:
                print(json.dumps(dict(processed_pairs=processed, total_pairs=len(pairs),
                    windows=dict(counts), rejected_pairs=len(rejections))), flush=True)
    temporary.replace(args.output)
    audit = dict(schema='shared-stage-window-audit-v1', manifest_sha256=manifest_sha,
        windows_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(), segmentation=args.segmentation,
        source_pairs=len(pairs), windows=dict(counts), per_task_windows=[dict(split=s, task_id=t, windows=n)
        for (s, t), n in sorted(tasks.items())], rejected_pairs=rejections,
        human_reviewed=False, test_used=False, teacher_query_future_in_inputs=False)
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps({k: v for k, v in audit.items() if k != 'rejected_pairs'}), flush=True)


if __name__ == '__main__':
    main()
