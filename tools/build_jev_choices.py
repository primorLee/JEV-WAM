"""Build automatic next-segment examples after task and episode partitioning."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ego_bridge.jev_full_ego import SCHEMA
from ego_bridge.segment_conditioning import BoundSegment
from ego_bridge.task_partitions import verify_training_roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--stage-windows', type=Path, required=True)
    parser.add_argument('--alignment-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=61110201)
    args = parser.parse_args()
    source = json.loads(args.manifest.read_text())
    verify_training_roles(source['episodes'])
    source_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    rows = {row['id']: row for row in source['episodes']}
    @lru_cache(maxsize=128)
    def native_indices(uid):
        with np.load(rows[uid]['file'], allow_pickle=False) as file:
            return file['native_indices'].copy()
    geometry = defaultdict(list)
    split_of = {}
    for path in sorted(args.alignment_data.glob('*.jsonl')):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            row = rows[item['episode']]
            lo, hi = item['interval']
            bound = BoundSegment(row['id'], row['sha256'], lo, hi)
            geometry[row['id']].append(dict(segment=bound.record(), geometry_file=item['geometry_file'],
                geometry_file_sha256=item['geometry_file_sha256'], token_count=item['sampled_frames']))
            split_of[row['id']] = item['split']
    pools = defaultdict(lambda: defaultdict(list))
    for uid, split in split_of.items():
        row = rows[uid]
        # All training roles obey both the source WAM split and the frozen
        # JEV episode split. Validation uses the three held-out tuning tasks.
        if split == 'train' and row['split'] == 'train':
            pools['train'][row['episode_index']//550].append(uid)
        elif split == 'validation_unseen' and row['split'] == 'validation':
            pools['validation'][row['episode_index']//550].append(uid)
    args.output.mkdir(parents=True, exist_ok=True)
    image_jobs, counts, rejected = {}, Counter(), Counter()
    handles = {name: (args.output/(name+'.jsonl.writing')).open('w') for name in ('train','validation')}
    try:
        for line in args.stage_windows.read_text().splitlines():
            label = json.loads(line)
            if label['manifest_sha256'] != source_sha:
                raise ValueError('Shared window manifest identity changed')
            split, a, b = label['split'], label['support_id'], label['query_id']
            if split not in handles:
                continue
            allowed = 'train' if split == 'train' else 'validation_unseen'
            if split_of.get(a) != allowed or split_of.get(b) != allowed:
                rejected['episode_partition'] += 1
                continue
            task = rows[b]['episode_index']//550
            others = sorted(set(pools[split])-{task})
            if len(others) < 2:
                rejected['fewer_than_two_other_tasks'] += 1
                continue
            key = f'{b}:{label["query_frame"]}:{a}:{args.seed}'
            rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest(), 16))
            negative_tasks = rng.sample(others, 2)
            demos = [a]+[rng.choice(pools[split][t]) for t in negative_tasks]
            rng.shuffle(demos)
            bank = []
            for group, uid in enumerate(demos):
                for candidate in geometry[uid]:
                    bank.append(dict(candidate, demo_group=group))
            rng.shuffle(bank)
            if not set(label['accepted_segment_ids']) <= {c['segment']['segment_id'] for c in bank}:
                raise ValueError('Pseudo-label is not bound to the candidate geometry')
            row = rows[b]
            native = int(native_indices(b)[label['query_frame']])
            if native/30 > label['query_frame']/20+1e-7:
                raise ValueError('B image is from the future')
            images = []
            for view in ('head','left_wrist','right_wrist'):
                video = row['videos'][view]
                absolute = round(video['from_timestamp']*30)+native
                digest = hashlib.sha256(f"{video['sha256']}:{absolute}:256:pyav-triview-v2".encode()).hexdigest()
                path = f'images/{digest[:2]}/{digest}.jpg'
                images.append(dict(view=view, image=path))
                image_jobs[path] = dict(path=path, video=video['path'], video_sha256=video['sha256'],
                    native_frame=absolute, view=view)
            item = dict(schema=SCHEMA, id=hashlib.sha256(key.encode()).hexdigest()[:24],
                split=split, task_text=row['instruction'], task_id=task, query_images=images,
                candidates=bank, accepted_segment_ids=label['accepted_segment_ids'],
                provenance=dict(query_id=b, support_id=a, query_frame=label['query_frame'],
                    negative_ids=[uid for uid in demos if uid != a], source=label['source'],
                    human_reviewed=False, manifest_sha256=source_sha,
                    query_future_in_model_inputs=False))
            handles[split].write(json.dumps(item)+'\n')
            counts[split] += 1
    finally:
        for stream in handles.values():
            stream.close()
    for split in handles:
        (args.output/(split+'.jsonl.writing')).replace(args.output/(split+'.jsonl'))
    (args.output/'image_jobs.json').write_text(json.dumps(list(image_jobs.values()), indent=2)+'\n')
    supervised=sorted({json.loads(line)['task_id'] for line in (args.output/'train.jsonl').read_text().splitlines()})
    (args.output/'audit.json').write_text(json.dumps(dict(schema=SCHEMA, counts=dict(counts),
        exclusions=dict(rejected), candidate_pool_training_task_ids=sorted(pools['train']),
        supervised_training_task_ids=supervised, seed=args.seed,
        source_manifest_sha256=source_sha, human_reviewed=False, test_used=False,
        candidate_contract='complete target demonstration plus two complete other-task demonstrations'), indent=2)+'\n')
    print(json.dumps(dict(counts=dict(counts), exclusions=dict(rejected), training_tasks=len(pools['train']))), flush=True)


if __name__ == '__main__':
    main()
