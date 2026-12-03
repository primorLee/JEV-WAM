"""Task-level held-out split shared by every preprocessing and training stage.

Held-out task IDs index the alphabetical RoboTwin task list in
``robotwin_tasks.TASKS``; see also ``configs/robotwin_task_splits.json``.
"""
import hashlib

VALIDATION_TASKS = (4, 13, 36)
TEST_TASKS = (2, 6, 46)
HELDOUT_TASKS = frozenset(VALIDATION_TASKS + TEST_TASKS)
EPISODES_PER_TASK = 550


def task_index(episode):
    if isinstance(episode, str):
        episode = int(episode.rsplit('/', 1)[-1])
    if isinstance(episode, bool) or int(episode) != episode or not 0 <= episode < 27500:
        raise ValueError('Expected a RoboTwin episode index in [0,27500)')
    return int(episode) // EPISODES_PER_TASK


def wam_split(episode, uid=None):
    task = task_index(episode)
    if task in VALIDATION_TASKS:
        return 'validation'
    if task in TEST_TASKS:
        return 'test'
    uid = uid or f'robotwin/{int(episode):05d}'
    bucket = int.from_bytes(hashlib.sha256(('20261011:' + uid).encode()).digest()[:8], 'big') % 100
    return 'train' if bucket < 90 else 'validation' if bucket < 95 else 'test'


def alignment_split(episode, geometry_sha, seed='jev-20261103-frozen'):
    task = task_index(episode)
    if task in VALIDATION_TASKS:
        return 'validation_unseen'
    if task in TEST_TASKS:
        return 'test_unseen'
    bucket = int(hashlib.sha256((geometry_sha + seed).encode()).hexdigest()[:8], 16) % 20
    return 'validation_seen' if bucket == 0 else 'test_seen' if bucket == 1 else 'train'


def verify_training_roles(rows):
    """Reject held-out tasks in any A/B/negative training role, including aliases."""
    for row in rows:
        if row['split'] == 'train' and task_index(row['episode_index']) in HELDOUT_TASKS:
            raise ValueError('Held-out task leaked into training: ' + row['id'])


def task_receipt(rows, pairs, names):
    verify_training_roles(rows)
    lookup = {row['id']: row for row in rows}
    receipt = []
    for task, name in enumerate(names):
        task_rows = [row for row in rows if task_index(row['episode_index']) == task]
        task_pairs = [p for p in pairs if task_index(lookup[p['query_id']]['episode_index']) == task]
        counts = {}
        for split in ('train', 'validation', 'test'):
            chosen = [p for p in task_pairs if p['split'] == split and p['support_id'] is not None]
            for pair in chosen:
                support, query = lookup[pair['support_id']], lookup[pair['query_id']]
                if (support['id'] == query['id'] or support['split'] != split
                        or task_index(support['episode_index']) != task):
                    raise ValueError('Cross-task, cross-split or self pairing')
            counts[split] = dict(episodes=sum(row['split'] == split for row in task_rows),
                                 paired_queries=len(chosen),
                                 paired_windows=sum(len(pair['starts']) for pair in chosen))
        receipt.append(dict(task_id=task, task=name, heldout=task in HELDOUT_TASKS, **counts))
    return dict(schema='robotwin-task-exclusion-v1',
                validation_tasks=list(VALIDATION_TASKS), test_tasks=list(TEST_TASKS),
                training_tasks=44, tasks=receipt, split_approved=False,
                note='Check per-task pairing counts before fixing the split.')
