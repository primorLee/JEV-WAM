"""Build JEV stage-1 alignment data from a RoboTwin bimanual manifest.

Every episode of the non-held-out tasks is segmented at gripper events. Each
segment keeps its full event-adaptive EGO geometry plus synchronized three-view
anchor images at its keyframes; stage 1 aligns EGO tokens at those exact times
with frozen Qwen3.5 vision features.

Geometry preparation and image decoding are separate resumable steps
(``--materialize-images``). The dataset_verified receipt is published only when
every anchor image is present.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ego_bridge.event_context import EventSamplingConfig, event_context_indices
from ego_bridge.jev import segment_demonstration
from ego_bridge.jev_stage_supervision import segment_keyframes
from ego_bridge.robotwin_data import context, VIEW_ORDER
from ego_bridge.segment_conditioning import candidates
from ego_bridge.task_partitions import alignment_split, VALIDATION_TASKS, TEST_TASKS


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix+'.writing')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def prepare(manifest_path, run, segmentation, workers):
    if (run/'GEOMETRY_PREPARED.json').exists():
        raise ValueError('Use a new run root; prepared alignment data is immutable')
    data = run/'alignment_data'
    data.mkdir(parents=True, exist_ok=True)
    (data/'arrays').mkdir(exist_ok=True)
    manifest_sha = sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    rows = manifest['episodes']
    def convert(row):
        raw = Path(row['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Geometry changed: '+row['id'])
        with np.load(io.BytesIO(raw), allow_pickle=False) as source:
            geometry = {key: source[key] for key in source.files}
        split = alignment_split(row['episode_index'], row['sha256'])
        output = []
        for segment in candidates(row, geometry, segmentation):
            lo, hi = segment.start_frame, segment.end_frame
            closed = geometry['closed'][lo:hi+1]
            keyframes = segment_keyframes(geometry, segment)
            for budget in (64, 128):
                try:
                    retained, sampling = event_context_indices(closed, EventSamplingConfig(max_frames=budget),
                                                              extra_anchors=[f-lo for f in keyframes])
                    selected = retained+lo
                    if len(selected) <= budget:
                        break
                except ValueError:
                    if budget == 128:
                        raise
            else:
                raise ValueError('Full EGO event/anchor budget exceeded: '+row['id'])
            ict, valid = context(geometry, selected, dict(mean=[0,0,0], std=[1,1,1]))
            arrays = dict(ict=ict[:, :2], valid=valid[:, :2], source_indices=selected,
                times=(geometry['timestamp'][selected]-geometry['timestamp'][lo]).astype(np.float32))
            anchors, images = [], []
            for frame in keyframes:
                paths = []
                for view in VIEW_ORDER:
                    video = row['videos'][view]
                    native = int(geometry['native_indices'][frame])
                    if native/30 > frame/20+1e-7:
                        raise ValueError('Anchor image comes from the future')
                    absolute = round(video['from_timestamp']*30)+native
                    key = hashlib.sha256(f"{video['sha256']}:{absolute}:256:pyav-triview-v2".encode()).hexdigest()
                    path = f'images/{key[:2]}/{key}.jpg'
                    paths.append(path)
                    images.append(dict(path=path, video=video['path'], video_sha256=video['sha256'],
                                       native_frame=absolute, view=view))
                anchors.append(dict(image=paths[0], images=paths,
                    time_index=int(np.flatnonzero(selected == frame)[0])))
            identity = hashlib.sha256(f"{row['id']}:{row['sha256']}:{lo}:{hi}:{segmentation}:triview-v2".encode()).hexdigest()[:24]
            record = dict(id=identity, episode=row['id'], geometry_sha256=row['sha256'],
                task=row['episode_index']//550, split=split, interval=[lo, hi], anchors=anchors,
                geometry_file=f'arrays/{identity}.npz', raw_frames=hi-lo+1, sampled_frames=len(selected),
                sampling_budget=budget, label_kind='exact time alignment, no choice label',
                semantic_boundaries_verified=False)
            output.append((record, arrays, images))
        return output
    items, all_arrays, image_jobs, sums, squares, count = [], {}, {}, np.zeros(3), np.zeros(3), 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, group in enumerate(pool.map(convert, rows), 1):
            for record, arrays, images in group:
                items.append(record); all_arrays[record['id']] = arrays
                for image in images:
                    previous = image_jobs.setdefault(image['path'], image)
                    if previous != image:
                        raise ValueError('Visual anchor identity collision')
                if record['split'] == 'train':
                    xyz = np.concatenate([arrays['ict'][..., start:start+3].reshape(-1, 3)
                                          for start in (1, 10, 19)]).astype(np.float64)
                    sums += xyz.sum(0); squares += (xyz*xyz).sum(0); count += len(xyz)
            if i % 500 == 0:
                print(json.dumps(dict(prepared_episodes=i, total_episodes=len(rows), intervals=len(items))), flush=True)
    if count == 0:
        raise ValueError('No alignment training frames')
    mean, std = sums/count, np.maximum(np.sqrt(np.maximum(squares/count-(sums/count)**2, 0)), .01)
    training_tasks = sorted({x['task'] for x in items if x['split'] == 'train'})
    if len(training_tasks) != 44 or set(training_tasks) & set(VALIDATION_TASKS+TEST_TASKS):
        raise ValueError('Expanded training data does not cover exactly the 44 allowed tasks')
    write(data/'normalization.json', dict(mean=mean.tolist(), std=std.tolist(), fit_split='train',
        count=count, fit_episode_ids=sorted({x['episode'] for x in items if x['split'] == 'train'})))
    def save(record):
        arrays = all_arrays.pop(record['id'])
        for begin in (1, 10, 19):
            arrays['ict'][..., begin:begin+3] = (arrays['ict'][..., begin:begin+3]-mean)/(std+1e-8)
        target = data/record['geometry_file']
        temporary = target.with_suffix('.writing.npz')
        np.savez_compressed(temporary, **arrays); temporary.replace(target)
        record['geometry_file_sha256'] = sha(target)
        return dict(path=record['geometry_file'], bytes=target.stat().st_size, sha256=record['geometry_file_sha256'])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inventory = list(pool.map(save, items))
    for split in ('train','validation_seen','validation_unseen','test_seen','test_unseen'):
        with (data/(split+'.jsonl')).open('w') as stream:
            for record in items:
                if record['split'] == split:
                    stream.write(json.dumps(record)+'\n')
    contract = dict(schema='jev-split-20261103-v1', seed='jev-20261103-frozen',
        heldout=dict(validation_unseen_tasks=list(VALIDATION_TASKS), test_unseen_tasks=list(TEST_TASKS)),
        seen_episode_rule='sha256(geometry SHA + seed) first8 hex modulo20: 0 validation; 1 test; others train',
        all_roles_must_obey=True, heldout_tasks_excluded_from_warmup=True,
        source_manifest_sha256=manifest_sha, old_model_not_used=True)
    write(data/'split_contract.json', contract)
    write(data/'audit.json', dict(episodes=len(rows), intervals=len(items), training_tasks=training_tasks,
        counts=dict(Counter(x['split'] for x in items)), views=list(VIEW_ORDER),
        visual_target='mean of three synchronized frozen Qwen visual features',
        test_used_for_training=False, source_manifest_sha256=manifest_sha))
    for path in data.glob('*.json*'):
        if path.name != 'inventory.json':
            inventory.append(dict(path=path.name, bytes=path.stat().st_size, sha256=sha(path)))
    write(data/'inventory.json', inventory)
    write(run/'image_jobs.json', list(image_jobs.values()))
    write(run/'GEOMETRY_PREPARED.json', dict(intervals=len(items), images=len(image_jobs),
        training_tasks=training_tasks, segmentation=segmentation,
        dataset_inventory_sha256=sha(data/'inventory.json'), images_verified=False))


def materialize(run, workers):
    import av
    from PIL import Image
    jobs = json.loads((run/'image_jobs.json').read_text())
    images = run/'images_dataset'
    groups = defaultdict(list)
    for job in jobs:
        groups[job['video']].append(job)
    def decode(group):
        path, requested = group
        if not Path(path).is_file():
            return [], path
        if sha(Path(path)) != requested[0]['video_sha256']:
            raise ValueError('Anchor video source hash changed')
        wanted = defaultdict(list)
        for job in requested:
            wanted[job['native_frame']].append(job)
        receipts = []
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_count = 2
            for frame in container.decode(stream):
                native = round(float(frame.pts*stream.time_base)*30)
                if native not in wanted:
                    continue
                rgb = frame.to_image().convert('RGB').resize((256, 256), Image.Resampling.BOX)
                for job in wanted.pop(native):
                    target = images/job['path']; target.parent.mkdir(parents=True, exist_ok=True)
                    rgb.save(target, format='JPEG', quality=95)
                    receipts.append(dict(path=job['path'], sha256=sha(target), bytes=target.stat().st_size))
                if not wanted:
                    break
        if wanted:
            raise ValueError('Missing requested native frames in video')
        return receipts, None
    inventory, missing = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number, (receipts, absent) in enumerate(pool.map(decode, groups.items()), 1):
            inventory.extend(receipts)
            if absent:
                missing.append(absent)
            if number % 10 == 0:
                write(run/'image_progress.json',dict(expected_images=len(jobs),verified_images=len(inventory),
                    videos_processed=number,total_videos=len(groups),missing_videos=missing))
                print(json.dumps(dict(videos_processed=number,total_videos=len(groups),
                    images_verified=len(inventory),expected_images=len(jobs))),flush=True)
    images.mkdir(parents=True, exist_ok=True)
    write(images/'file_inventory.json', inventory)
    write(run/'image_progress.json', dict(expected_images=len(jobs), verified_images=len(inventory), missing_videos=missing))
    if missing:
        print(json.dumps(dict(phase='waiting_for_videos', missing=len(missing), images_ready=len(inventory))), flush=True)
        return 2
    receipt = dict(images_verified=len(inventory), views=list(VIEW_ORDER))
    if (run/'alignment_data/inventory.json').exists():
        receipt.update(inventory_sha256=sha(run/'alignment_data/inventory.json'), label_kind='exact_time_alignment_only')
    else:
        receipt.update(train_sha256=sha(run/'train.jsonl'), validation_sha256=sha(run/'validation.jsonl'),
                       label_kind='automatic_next_continuation')
    write(run/'dataset_verified.json', receipt)
    print('All three-view anchors and geometry verified', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--segmentation', choices=['event','equal'], default='event')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--materialize-images', action='store_true')
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)
    if args.materialize_images:
        return materialize(args.run_root, args.workers)
    if args.manifest is None:
        parser.error('--manifest is required for geometry preparation')
    prepare(args.manifest, args.run_root, args.segmentation, args.workers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
