"""Fetch the pinned public RoboTwin LeRobot dataset with resumable verification.

1. The file inventory of ``lerobot/robotwin_unified`` at the pinned revision is
   read from the Hugging Face Hub tree API and stored as
   ``AUDIT_DIR/robotwin_source.json`` (reused if it already exists).
2. Every file is downloaded with HTTP range resumption and verified against the
   published size and content hash (LFS SHA-256 or git blob SHA-1).

``build_robotwin_bimanual.py`` reads the same inventory to bind video hashes.
Set ``HF_ENDPOINT`` to use a Hub mirror.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ego_bridge.paths import data_root, output_root
from ego_bridge.robotwin_tasks import SOURCE

LOCK = threading.Lock()
PROGRESS = {}


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    if algorithm == 'sha1':
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_inventory(path, endpoint, repository, revision):
    """Record the complete recursive file listing of the pinned revision."""
    session = requests.Session()
    url = f'{endpoint}/api/datasets/{repository}/tree/{revision}'
    params = dict(recursive='true', expand='false')
    files = []
    while url:
        response = session.get(url, params=params, timeout=(20, 120))
        response.raise_for_status()
        files.extend(response.json())
        url, params = response.links.get('next', {}).get('url'), None
    if not any(x.get('type') == 'file' for x in files):
        raise ValueError('Empty repository inventory')
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(dict(repository=repository, revision=revision, next=None,
                                         files=files), indent=2))
    os.replace(temporary, path)


def fetch(row, revision, repository, endpoint, dest, min_free_bytes):
    relative = Path(row['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe repository path')
    target = dest / relative
    if not target.resolve().is_relative_to(dest.resolve()) or target.is_symlink():
        raise ValueError('Destination escapes the dataset directory')
    target.parent.mkdir(parents=True, exist_ok=True)
    size = row['size']
    lfs = row.get('lfs') or {}
    expected = lfs.get('oid') or row.get('oid')
    algorithm = 'sha256' if lfs else 'sha1'
    if not expected:
        raise ValueError('Missing published content hash')
    if target.exists():
        if target.stat().st_size != size or digest(target, algorithm) != expected:
            raise ValueError('Previously finalized file failed verification: ' + str(relative))
        return dict(path=row['path'], bytes=size, hash=expected, algorithm=algorithm, reused=True)
    partial = target.with_name(target.name + '.partial')
    if partial.is_symlink():
        raise ValueError('Unexpected partial-file link')
    session = requests.Session()
    errors = []
    for attempt in range(6):
        try:
            if shutil.disk_usage(dest).free < min_free_bytes:
                raise RuntimeError('Free disk space below the configured minimum; download paused')
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > size:
                raise ValueError('Partial file exceeds the published size')
            if offset < size:
                url = f'{endpoint}/datasets/{repository}/resolve/{revision}/{row["path"]}'
                headers = {'Range': f'bytes={offset}-'} if offset else {}
                with session.get(url, headers=headers, stream=True, timeout=(20, 60)) as response:
                    response.raise_for_status()
                    if offset and response.status_code == 206:
                        if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                            raise ValueError('Invalid resumed byte range')
                    elif offset and response.status_code == 200:
                        offset = 0
                    elif response.status_code not in (200, 206):
                        raise ValueError('Unexpected download status')
                    with partial.open('ab' if offset else 'wb') as stream:
                        current = offset
                        for block in response.iter_content(4 * 1024 * 1024):
                            if not block:
                                continue
                            stream.write(block)
                            current += len(block)
                            if current > size:
                                raise ValueError('Server returned more bytes than the pinned file size')
                            with LOCK:
                                PROGRESS[row['path']] = current
                        stream.flush()
                        os.fsync(stream.fileno())
            if partial.stat().st_size != size:
                raise IOError('Incomplete dataset file')
            if digest(partial, algorithm) != expected:
                raise ValueError('Published content hash mismatch: ' + str(relative))
            os.replace(partial, target)
            with LOCK:
                PROGRESS.pop(row['path'], None)
            return dict(path=row['path'], bytes=size, hash=expected, algorithm=algorithm, reused=False)
        except (requests.RequestException, OSError) as exc:
            # Avoid storing signed redirect URLs or HTTP headers in logs.
            errors.append(type(exc).__name__)
            time.sleep(min(2**attempt, 20))
    raise RuntimeError('Download retries exhausted for ' + row['path'] + ': ' + ','.join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dest', type=Path, default=data_root() / 'robotwin_lerobot_v3',
                        help='Dataset directory (default: $EGO_DATA_ROOT/robotwin_lerobot_v3)')
    parser.add_argument('--audit-dir', type=Path, default=output_root() / 'preparation/robotwin',
                        help='Inventory and progress receipts (default: $EGO_OUTPUT_ROOT/preparation/robotwin)')
    parser.add_argument('--repository', default=SOURCE['repository'])
    parser.add_argument('--revision', default=SOURCE['revision'])
    parser.add_argument('--endpoint', default=os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--min-free-gib', type=float, default=100.)
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    job, dest = args.audit_dir.resolve(), args.dest.resolve()
    job.mkdir(parents=True, exist_ok=True)
    inventory = job / 'robotwin_source.json'
    if not inventory.exists():
        write_inventory(inventory, args.endpoint, args.repository, args.revision)
    source = json.loads(inventory.read_text())
    if (source['repository'] != args.repository or source['revision'] != args.revision
            or source.get('next')):
        raise ValueError('Repository inventory incomplete or for another revision')
    if args.inventory_only:
        return
    lock = (job / 'download.lock').open('a')
    try:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass  # Single-writer locking is only available on POSIX systems.
    dest.mkdir(parents=True, exist_ok=True)
    rows = [x for x in source['files'] if x['type'] == 'file']
    # Metadata and action tables first; then all three videos for the first shard.
    def order(row):
        name = row['path']
        if name.startswith('meta/') or name.endswith('.md') or name == '.gitattributes':
            return (0, name)
        if name.startswith('data/'):
            return (1, name)
        return (2, Path(name).name, name)
    rows.sort(key=order)
    stats = dict(phase='downloading', repository=source['repository'],
                 revision=source['revision'], total_files=len(rows),
                 total_bytes=sum(x['size'] for x in rows), verified_files=0, verified_bytes=0,
                 started_unix=time.time(), errors=[], workers=args.workers)
    def save():
        with LOCK:
            stats['in_flight_bytes'] = sum(PROGRESS.values())
            stats['in_flight_files'] = len(PROGRESS)
        stats['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        stats['free_bytes'] = shutil.disk_usage(dest).free
        temporary = job / 'download_status.json.writing'
        temporary.write_text(json.dumps(stats, indent=2))
        os.replace(temporary, job / 'download_status.json')
    save()
    minimum = int(args.min_free_gib * 2**30)
    with (job / 'download_verified.jsonl').open('a', buffering=1) as ledger:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(fetch, row, source['revision'], source['repository'], args.endpoint,
                                   dest, minimum): row for row in rows}
            while futures:
                done, _ = concurrent.futures.wait(futures, timeout=5, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    row = futures.pop(future)
                    try:
                        result = future.result()
                        ledger.write(json.dumps(result) + '\n')
                        stats['verified_files'] += 1
                        stats['verified_bytes'] += result['bytes']
                    except Exception as exc:
                        stats['errors'].append(dict(path=row['path'], error=repr(exc)))
                save()
    stats['phase'] = 'complete' if not stats['errors'] else 'incomplete'
    stats['elapsed_seconds'] = time.time() - stats['started_unix']
    save()
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
