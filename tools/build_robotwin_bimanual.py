"""Build all-episode bimanual EGO geometry records and A/B pairs from pinned LeRobot v3 tables.

Each episode becomes 20 Hz left/right end-effector poses (URDF forward kinematics
of the recorded joint targets) plus continuous gripper closure. The manifest pairs
every query episode B with an independent same-instruction demonstration A.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ego_bridge.paths import data_root, env_path, output_root
from ego_bridge.robotwin_data import AlohaKinematics, PROTOCOL, VIEW_ORDER
from ego_bridge.robotwin_tasks import TASKS, URDF_SHA256
from ego_bridge.skeleton_data import invert_poses
from ego_bridge.task_partitions import wam_split, task_receipt

JOB = output_root()/'preparation/robotwin'
DATA = data_root()/'robotwin_lerobot_v3'
OUT = output_root()/'datasets/robotwin_bimanual'


def dump(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def convert_episode(item, metadata, fk, inventory, geometry, holdout):
    episode, data = item
    episode = int(episode)
    m = metadata[episode]
    data = data.sort_values('frame_index')
    n = len(data)
    uid = f'robotwin/{episode:05d}'
    if n != m['length'] or not np.array_equal(data.frame_index.to_numpy(), np.arange(n)):
        raise ValueError('Incomplete episode table')
    stamp = data.timestamp.to_numpy().astype(np.float64)
    if np.max(np.abs(stamp-stamp[0]-np.arange(n)/30)) > .0001:
        raise ValueError('Native timestamps differ from metadata')
    q = np.stack(data['observation.state']).astype(np.float64)
    actions = np.stack(data['action']).astype(np.float64)
    error = float(np.max(abs(q[1:]-actions[:-1])))
    if error > 1e-5 or not np.isfinite(q).all():
        raise ValueError('Action/state alignment or finiteness failed')
    if np.min(q[:, [6, 13]]) < -1e-5 or np.max(q[:, [6, 13]]) > 1+1e-5:
        raise ValueError('Gripper opening must be in [0,1]')
    length = int(np.floor((n-1)*20/30+1e-8))+1
    times, native_times = np.arange(length)/20, np.arange(n)/30
    joint20 = np.stack([np.interp(times, native_times, q[:, i]) for i in range(14)], axis=1)
    tcp = np.stack([fk.tcp(joint20[:, :6], 'left'), fk.tcp(joint20[:, 7:13], 'right')], axis=1)
    closed = (1-joint20[:, [6, 13]]).clip(0, 1).astype(np.float32)
    native = np.floor(times*30+1e-8).astype(np.int32)
    if length < 5:
        raise ValueError('Episode is too short: '+uid)
    bucket = int.from_bytes(hashlib.sha256(('20261011:'+uid).encode()).digest()[:8], 'big') % 100
    split = wam_split(episode, uid) if holdout else 'train' if bucket < 90 else 'validation' if bucket < 95 else 'test'
    total, total2, count = np.zeros(3), np.zeros(3), 0
    if split == 'train':
        blocks = [tcp[:, :, :3, 3]]
        for hand in (0, 1):
            blocks.append((invert_poses(tcp)@tcp[:, hand:hand+1])[:, :, :3, 3])
        xyz = np.concatenate(blocks).reshape(-1, 3).astype(np.float64)
        total, total2, count = xyz.sum(0), (xyz*xyz).sum(0), len(xyz)
    path = geometry/f'{episode:05d}.npz'
    arrays = dict(tcp=tcp, closed=closed, native_indices=native, timestamp=times.astype(np.float32))
    reuse = False
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as old:
                reuse = all(np.array_equal(old[key], value) for key, value in arrays.items())
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            reuse = False
    if not reuse:
        temporary = path.with_suffix('.writing.npz')
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    videos = {}
    for view, key in zip(VIEW_ORDER, ('cam_high', 'cam_left_wrist', 'cam_right_wrist')):
        prefix = 'videos/observation.images.'+key
        relative = f"{prefix}/chunk-{int(m[prefix+'/chunk_index']):03d}/file-{int(m[prefix+'/file_index']):03d}.mp4"
        inv = inventory[relative]
        videos[view] = dict(path=str(DATA/relative), from_timestamp=float(m[prefix+'/from_timestamp']),
            to_timestamp=float(m[prefix+'/to_timestamp']), sha256=inv['lfs']['oid'], bytes=inv['size'])
    tasks = list(m['tasks'])
    if len(tasks) != 1:
        raise ValueError('Expected one recorded instruction per episode')
    instruction = str(tasks[0])
    row = dict(id=uid, episode_index=episode, split=split, file=str(path), sha256=sha,
        instruction=instruction, instruction_key=' '.join(instruction.lower().split()), native_frames=n,
        frames=length, source_seconds=n/30, interval_seconds=(n-1)/30, videos=videos)
    return row, total, total2, count, error


def main():
    global OUT, DATA, JOB
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA,
                        help='Local copy of lerobot/robotwin_unified (default: $EGO_DATA_ROOT/robotwin_lerobot_v3)')
    parser.add_argument('--output', type=Path, default=OUT,
                        help='Manifest and geometry output (default: $EGO_OUTPUT_ROOT/datasets/robotwin_bimanual)')
    parser.add_argument('--audit-dir', type=Path, default=JOB,
                        help='Progress/verification receipts (default: $EGO_OUTPUT_ROOT/preparation/robotwin)')
    parser.add_argument('--source', type=Path,
                        help='File inventory written by download_robotwin_lerobot.py (default: AUDIT_DIR/robotwin_source.json)')
    parser.add_argument('--robot-assets', type=Path, default=env_path('ROBOTWIN_ASSETS_DIR'),
                        help='RoboTwin embodiments/aloha-agilex directory (default: $ROBOTWIN_ASSETS_DIR)')
    parser.add_argument('--round-task-holdout', action='store_true',
                        help='Exclude the held-out tasks of task_partitions.py from training and pair A/B within a task')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    DATA, OUT, JOB = args.data.resolve(), args.output.resolve(), args.audit_dir.resolve()
    JOB.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    geometry = OUT/'geometry'; geometry.mkdir(exist_ok=True)
    source = json.loads((args.source or JOB/'robotwin_source.json').read_text())
    inventory = {x['path']:x for x in source['files'] if x['type']=='file'}
    info = json.loads((DATA/'meta/info.json').read_text())
    if info['fps'] != 30 or info['total_episodes'] != 27500:
        raise ValueError('Unexpected pinned dataset version')
    meta = pq.read_table(DATA/'meta/episodes/chunk-000/file-000.parquet').to_pandas()
    metadata = {int(x['episode_index']):x for x in meta.to_dict('records')}
    assets = args.robot_assets
    if args.round_task_holdout:
        if hashlib.sha256((assets/'urdf/arx5_description_isaac.urdf').read_bytes()).hexdigest() != URDF_SHA256:
            raise ValueError('Held-out-task builds require the pinned RoboTwin aloha-agilex URDF')
    fk = AlohaKinematics(assets/'urdf/arx5_description_isaac.urdf',assets/'config.yml')
    rows=[]; total=np.zeros(3); total2=np.zeros(3); count=0; maximum_alignment=0.
    camera_keys = ('cam_high','cam_left_wrist','cam_right_wrist')
    for file in sorted((DATA/'data').glob('chunk-*/*.parquet')):
        df=pq.read_table(file,columns=['observation.state','action','timestamp','frame_index','episode_index']).to_pandas()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            convert = lambda item: convert_episode(item, metadata, fk, inventory, geometry, args.round_task_holdout)
            for row, sums, squares, points, error in pool.map(convert, df.groupby('episode_index', sort=True)):
                rows.append(row); total += sums; total2 += squares; count += points
                maximum_alignment = max(maximum_alignment, error)
                if len(rows) % 100 == 0:
                    dump(JOB/'manifest_progress.json', dict(episodes=len(rows), total_episodes=27500,
                         workers=args.workers, updated_utc=datetime.now(timezone.utc).isoformat()))
        dump(JOB/'manifest_progress.json',dict(episodes=len(rows),total_episodes=27500,updated_utc=datetime.now(timezone.utc).isoformat()))
    if len(rows)!=27500 or sum(r['native_frames'] for r in rows)!=info['total_frames']:
        raise ValueError('Full dataset inventory does not match generated records')
    rows.sort(key=lambda r:r['episode_index'])
    groups=defaultdict(list)
    for row in rows:
        key = (row['split'], row['instruction_key'], row['episode_index']//550 if args.round_task_holdout else None)
        groups[key].append(row['id'])
    pairs=[]
    by_id = {row['id']: row for row in rows}
    for row in rows:
        key = (row['split'], row['instruction_key'], row['episode_index']//550 if args.round_task_holdout else None)
        peers=groups[key]
        support=peers[(peers.index(row['id'])+1)%len(peers)] if len(peers)>1 else None
        if args.round_task_holdout and support is not None:
            position = peers.index(row['id'])
            support = next((peers[(position+offset) % len(peers)] for offset in range(1, len(peers))
                            if by_id[peers[(position+offset) % len(peers)]]['sha256'] != row['sha256']), None)
        pairs.append(dict(query_id=row['id'],support_id=support,split=row['split'],
                          starts=list(range(0,row['frames']-4,20))))
    mean=total/count;std=np.maximum(np.sqrt(total2/count-mean**2),.01)
    stats=dict(mean=mean.tolist(),std=std.tolist(),count=count,fit_split='train',
               blocks='absolute TCP plus TCP-to-left and TCP-to-right; both arms, all training frames')
    hours=sum(r['source_seconds'] for r in rows)/3600
    summary={split:dict(episodes=sum(r['split']==split for r in rows),
        hours=sum(r['source_seconds'] for r in rows if r['split']==split)/3600,
        windows=sum(len(p['starts']) for p in pairs if p['split']==split),
        paired_episodes=sum(p['split']==split and p['support_id'] is not None for p in pairs))
        for split in ('train','validation','test')}
    cfg=dict(fps=20,native_fps=30,horizon=60,observation_frames=21,max_context_frames=32,
             action_dimensions=20,observation_views=list(VIEW_ORDER),source_pool_hours=hours,
             training_unique_hours=summary['train']['hours'],window_stride=20,
             padding='repeat first history/last future frames; exclude padded future from action and video losses',
             source_clock='native frame counts divided by30; cameras/windows never counted twice',
             object_context='not present in the release; masked, no synthetic pose labels',
             action='left10 then right10; URDF TCP in footprint frame, closed=1-open',
             source_revision=source['revision'],persistent_latent_cache=False)
    manifest=dict(protocol=PROTOCOL,source=source['repository'],config=cfg,normalization=stats,episodes=rows,pairs=pairs)
    if args.round_task_holdout:
        exclusions = task_receipt(rows, pairs, TASKS)
        dump(OUT/'heldout_exclusion.json', exclusions)
        manifest['task_partition'] = dict(schema=exclusions['schema'],
            validation_tasks=exclusions['validation_tasks'], test_tasks=exclusions['test_tasks'],
            per_task_receipt='heldout_exclusion.json', split_approved=False)
    dump(OUT/'manifest.json',manifest)
    proof=dict(verified=True,episodes=len(rows),native_frames=info['total_frames'],hours=hours,
        interval_hours=sum(r['interval_seconds'] for r in rows)/3600,splits=summary,
        manifest_sha256=hashlib.sha256((OUT/'manifest.json').read_bytes()).hexdigest(),
        action_state_alignment_max=maximum_alignment,excluded_episodes=0,single_arm_filter=False,
        normalization=stats,source_revision=source['revision'],
        split_contract='six tasks excluded from training' if args.round_task_holdout else 'disjoint episodes; does not claim held-out tasks or layouts',
        paired_contract='exact normalized instruction, independent same-task A/B; unpaired queries excluded by strict dataset')
    dump(JOB/'data_verified.json',proof);print(json.dumps(proof),flush=True)


if __name__=='__main__': main()
