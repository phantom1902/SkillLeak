"""Final SkillLeak method component; historical experiment entry points omitted."""
from __future__ import annotations
import _release_paths
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch
import joblib
import numpy as np
SCRIPTS = Path(__file__).resolve().parent
PROJECT = _release_paths.REPO_ROOT
DEFAULT_SPLITS = _release_paths.DATA_ROOT / 'splits/grouped-folds.json'
DEFAULT_MANIFEST = Path(_release_paths.resolve('skill-pooled-20261130/split-manifest.json'))
DEFAULT_FLOW = Path(_release_paths.resolve('skill-interaction-representation-20261201/request-context-inputs.joblib'))
DEFAULT_RECORDS = Path(_release_paths.resolve('skill-balanced-20261130/records'))
DEFAULT_RESPONSE = Path(_release_paths.resolve('skill-balanced-20261130/aligned-inputs.joblib'))
DEFAULT_RESPONSE_MAP = Path(_release_paths.resolve('skill-balanced-20261130/response-event-map-v5.npz'))
DEFAULT_HISTOGRAM = Path(_release_paths.resolve('skill-interaction-representation-20261201/record-distribution-inputs/histogram.npz'))
DEFAULT_OUTPUT = Path(_release_paths.resolve('skill-paper-experiments-20261203/P1'))
SCHEMA = 'paper-v3-grouped-data-v1'

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)

def split_manifest(manifest, config, fold):
    if fold not in range(5):
        raise ValueError('fold must be in 0..4')
    result = dict(manifest)
    rows = []
    original_ids = [str(r['id']) for r in manifest['rows']]
    if len(set(original_ids)) != len(original_ids):
        raise ValueError('Duplicate original task ID')
    if set(original_ids) != set(config['bucket_by_id']) or set(original_ids) != set(config['component_by_id']):
        raise ValueError('The frozen P1 assignment must cover every task exactly')
    if sorted(config['known']) != sorted(manifest['known']) or sorted(config['unseen']) != sorted(manifest['unseen']):
        raise ValueError('Original seen/unseen class partition changed')
    for row in manifest['rows']:
        bucket = int(config['bucket_by_id'][row['id']])
        if bucket not in range(5):
            raise ValueError('Invalid frozen bucket')
        role = 'test' if bucket == fold else 'validation' if bucket == (fold + 1) % 5 else 'train'
        rows.append(dict(row, original_split=row['split'], original_group=row['group'], split=role, group=str(config['component_by_id'][row['id']]), outer_bucket=bucket))
    result.update(rows=rows, roles=dict(Counter((r['split'] for r in rows))), protocol='P1', outer_fold=fold, split_seed=config['seed'], grouping='within Skill, connected components of exact prompt OR fixture hash', learned_ancestors_reused=False)
    validate_split(result)
    return result

def validate_split(manifest):
    rows = manifest['rows']
    for key in ('group', 'prompt_sha256', 'fixture_sha256'):
        owners = {}
        for row in rows:
            if not row.get(key):
                raise ValueError(f"Missing {key}: {row['id']}")
            item = (row['label'], row[key])
            previous = owners.setdefault(item, row['split'])
            if previous != row['split']:
                raise ValueError(f'{key} crosses fold roles: {item}')
    for label in sorted({r['label'] for r in rows}):
        if {r['split'] for r in rows if r['label'] == label} != {'train', 'validation', 'test'}:
            raise ValueError(f'Class {label} lacks a data role')

def validate_tensors(manifest, data, reply=None, owners=None, exact=None):
    rows = manifest['rows']
    query = np.asarray([r['split'] != 'train' for r in rows])
    if np.any(data['native_x'][query]) or np.any(data['native_mask'][query]):
        raise ValueError('Nontrain native tensor is populated')
    if np.any(data['pairs'][query] != -1):
        raise ValueError('Nontrain event-to-native pairs are populated')
    if np.any(~np.isfinite(data['flow_x'])) or np.any(~np.isfinite(data['native_x'])):
        raise ValueError('Nonfinite sequence input')
    bi, fi = np.where(data['pairs'] >= 0)
    ni = data['pairs'][bi, fi]
    if len(bi) and (not np.all(data['flow_mask'][bi, fi]) or not np.all(data['native_mask'][bi, ni])):
        raise ValueError('Event pairs point outside a valid sequence')
    if reply is not None:
        query_replies = query[owners]
        if np.isfinite(reply['teacher'][query_replies]).any():
            raise ValueError('Nontrain response teacher is populated')
        if exact is not None and np.isfinite(exact[query_replies]).any():
            raise ValueError('Nontrain replay teacher is populated')

def clean_native(row, root):
    from staged_native_registration import registration_log
    path = registration_log(Path(row['run_dir']), root / 'merged-native', Path(row['source_root']), row['skill'])
    target = root / 'native-inputs' / (row['id'] + '.jsonl')
    target.parent.mkdir(parents=True, exist_ok=True)
    events = [json.loads(line) for line in path.read_text('utf-8-sig').splitlines()]
    events = [e for e in events if isinstance(e.get('message', {}), dict)]
    text = ''.join((json.dumps(e, ensure_ascii=False) + '\n' for e in events))
    if not target.exists() or target.read_text('utf8') != text:
        target.write_text(text, encoding='utf8')
    return (target, dict(original_native=str(path), original_native_sha256=sha(path), cleaned_native_sha256=sha(target)))

def pair_context_events(records, messages, flow_mask, compressed):
    from extract_skill35_responses import groups
    pairs = np.full(128, -1, np.int32)
    windows = []
    if compressed:
        return (pairs, [])
    for stream in np.unique(records[:, 3]):
        part = records[records[:, 3] == stream]
        upload = groups(part[part[:, 1] == 0][:, [0, 2]], 0.1)
        down = part[part[:, 1] == 1]
        if len(upload) > 64:
            return (pairs, [])
        for j, current in enumerate(upload):
            end = upload[j + 1][0] if j + 1 < len(upload) else np.inf
            response = down[(down[:, 0] >= current[1]) & (down[:, 0] < end)]
            windows.append((current[0], end, response[-1, 0] if len(response) else np.nan))
    windows.sort(key=lambda v: v[0])
    if len(windows) != int(flow_mask.sum()):
        return (pairs, [])
    possible = []
    for ni, message in enumerate(messages):
        lo, hi = (min(message['times']), max(message['times']))
        for fi, (start, stop, finish) in enumerate(windows):
            if start - 0.05 <= lo and hi < stop + 0.05 and np.isfinite(finish) and (abs(finish - hi) <= 5):
                possible.append((abs(finish - hi), fi, ni))
    used = set()
    distances = []
    for distance, fi, ni in sorted(possible):
        if ni not in used and pairs[fi] < 0:
            pairs[fi] = ni
            used.add(ni)
            distances.append(float(distance))
    return (pairs, distances)

def pair_events(records, messages, flow_mask, native_mask):
    from payloadfree_data import encode
    _, mask, windows, _ = encode(records)
    np.testing.assert_array_equal(mask, flow_mask)
    pairs = np.full(128, -1, np.int32)
    if len(messages) != int(native_mask.sum()) or len(windows) > 128:
        return (pairs, [])
    possible = []
    for ni, message in enumerate(messages):
        lo, hi = (min(message['times']), max(message['times']))
        for fi, (start, stop, finish, _) in enumerate(windows):
            if start - 0.05 <= lo and hi < stop + 0.05 and np.isfinite(finish) and (abs(finish - hi) <= 5):
                possible.append((abs(finish - hi), fi, ni))
    used = set()
    distances = []
    for distance, fi, ni in sorted(possible):
        if ni not in used and pairs[fi] < 0:
            pairs[fi] = ni
            used.add(ni)
            distances.append(float(distance))
    return (pairs, distances)

def train_task(row, root, records_root, flow_mask, response_steps):
    """Read one training-role transcript. Never called on a query row."""
    if row['split'] != 'train':
        raise ValueError('Native input preparation requires a fold-train task')
    import prepare_balanced_context_native as context
    import prepare_interaction_history as history
    from prepare_interaction_accounting import features as accounting
    from prepare_interaction_request_context import features as request_context
    from prepare_correct_replay_targets import sessions, size
    from balanced_skill_data import align_targets
    target, receipt = clean_native(row, root)
    folder = root / 'native-contexts'
    folder.mkdir(exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(context, 'POOLED', root))
        stack.enter_context(patch.object(history, 'POOLED', root))
        native, mask, messages, meta = context.native(row, folder)
        native[:, [16, 26, 34]] = 0.0
        native = np.concatenate((native, history.native_history(row), accounting(target), request_context(target)), axis=1)
    with np.load(records_root / (row['id'] + '.npz')) as archive:
        cache = {k: archive[k] for k in archive.files}
    pairs, distances = pair_events(cache['records'], messages, flow_mask, mask)
    replay_pairs, _ = pair_context_events(cache['records'], messages, cache['flow_mask'], meta['compressed'])
    teacher = align_targets(cache, target)
    exact = np.full((len(cache['response_mass']), 9), np.nan)
    if len(messages) == int(mask.sum()):
        parsed = sessions(target)
        for ri, fi in enumerate(response_steps):
            if fi < 0 or fi >= 128 or replay_pairs[fi] < 0:
                continue
            msg = messages[replay_pairs[fi]]
            ctx = parsed[msg['context']]
            ident = msg['id']
            blocks = list(ctx['messages'][ident].values())
            tools = [b for b in blocks if b.get('type') == 'tool_use']
            returned = [ctx['results'][b['id']] for b in tools if b.get('id') in ctx['results']]
            extra = ctx['extra'].get(ident, [])
            tool_bytes = sum((size(b.get('content')) for b in returned))
            injected = sum((size(b.get('text', '')) for b in extra))
            args = sum((size(b.get('input', {}).get('args', '')) - 2 for b in tools if b.get('name') == 'Skill'))
            loading = any((b.get('name') == 'Skill' and b.get('id') in ctx['results'] and (not ctx['results'][b['id']].get('is_error')) for b in tools))
            exact[ri] = [cache['response_growth'][ri] - tool_bytes - injected, size(blocks), tool_bytes, injected, args, loading, len(tools), sum((size(b) for b in tools)), len(extra)]
    return (dict(native_x=native.astype(np.float32), native_mask=mask, pairs=pairs, teacher=teacher, exact=exact), dict(receipt, **meta, paired_events=len(distances), time_errors=distances))

def assert_output_isolated(root):
    protected = [Path(_release_paths.resolve('skill-pooled-20261130')), Path(_release_paths.resolve('skill-balanced-20261130')), Path(_release_paths.resolve('skill-interaction-representation-20261201'))]
    for path in protected:
        if root.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Output must be isolated from the historical data/model roots')

def prepare_fold(fold, output=DEFAULT_OUTPUT, splits=DEFAULT_SPLITS, manifest_path=DEFAULT_MANIFEST, flow_path=DEFAULT_FLOW, records_root=DEFAULT_RECORDS, response_path=DEFAULT_RESPONSE, response_map=DEFAULT_RESPONSE_MAP):
    root = Path(output) / f'fold{fold}'
    assert_output_isolated(root)
    root.mkdir(parents=True, exist_ok=True)
    config = read_json(splits)
    if sha(manifest_path) != config['source_manifest_sha256']:
        raise ValueError('P1 assignment belongs to a different original manifest')
    manifest = split_manifest(read_json(manifest_path), config, fold)
    contract = dict(schema=SCHEMA, outer_fold=fold, splits_sha256=sha(splits), source_manifest_sha256=sha(manifest_path), deterministic_flow_sha256=sha(flow_path), response_input_sha256=sha(response_path), response_map_sha256=sha(response_map), adapter_sha256=sha(__file__))
    receipt_path = root / 'preparation-complete.json'
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get('inputs') != contract:
            raise ValueError('Completed preparation has changed inputs; choose a fresh output attempt')
        for key, path in receipt['artifacts'].items():
            if sha(root / path['file']) != path['sha256']:
                raise ValueError(f'Completed prepared artifact changed: {key}')
        return root
    saved_manifest = root / 'split-manifest.json'
    if saved_manifest.exists() and read_json(saved_manifest) != manifest:
        raise ValueError('Refusing to replace an existing fold assignment')
    save_json(saved_manifest, manifest)
    save_json(root / 'input-contract.json', contract)
    old_manifest, source = joblib.load(flow_path)
    response_manifest, _, source_reply, owners, response_hist = joblib.load(response_path)
    ids = [r['id'] for r in manifest['rows']]
    if ids != [r['id'] for r in old_manifest['rows']] or ids != [r['id'] for r in response_manifest['rows']]:
        raise ValueError('Deterministic traffic caches have a different task order')
    data = dict(flow_x=source['flow_x'], flow_mask=source['flow_mask'], native_x=np.zeros_like(source['native_x']), native_mask=np.zeros_like(source['native_mask']), pairs=np.full_like(source['pairs'], -1))
    reply = {key: value for key, value in source_reply.items() if not key.startswith('teacher')}
    reply['teacher'] = np.full_like(source_reply['teacher'], np.nan)
    exact = np.full((len(owners), 9), np.nan)
    with np.load(response_map) as archive:
        steps = archive['step']
    if len(steps) != len(owners):
        raise ValueError('Response-event map has a different response count')
    start = time.monotonic()
    native_root = root / 'native-task-cache'
    native_root.mkdir(exist_ok=True)
    details = []
    for ci, row in enumerate(manifest['rows']):
        if row['split'] != 'train':
            continue
        ri = np.flatnonzero(owners == ci)
        path = native_root / (row['id'] + '.npz')
        receipt = path.with_suffix('.json')
        if path.exists() and receipt.exists():
            metadata = read_json(receipt)
            if metadata['cache_sha256'] != sha(path) or metadata['adapter_sha256'] != contract['adapter_sha256']:
                raise ValueError('Changed per-task derivative; choose a fresh preparation attempt')
            with np.load(path) as archive:
                task = {k: archive[k] for k in archive.files}
        else:
            task, metadata = train_task(row, root, Path(records_root), data['flow_mask'][ci], steps[ri])
            np.savez_compressed(path, **task)
            metadata.update(id=row['id'], adapter_sha256=contract['adapter_sha256'], cache_sha256=sha(path))
            save_json(receipt, metadata)
        for key in ('native_x', 'native_mask', 'pairs'):
            data[key][ci] = task[key]
        if len(ri) != len(task['teacher']):
            raise ValueError('Response teacher count changed')
        reply['teacher'][ri] = task['teacher']
        exact[ri] = task['exact']
        details.append(metadata)
        if len(details) % 50 == 0 or len(details) == manifest['roles']['train']:
            progress = dict(status='preparing_fold_train_logs', fold=fold, completed=len(details), total=manifest['roles']['train'], seconds=time.monotonic() - start)
            save_json(root / 'preparation-progress.json', progress)
            print(json.dumps(progress), flush=True)
    validate_tensors(manifest, data, reply, owners, exact)
    joblib.dump((manifest, data), root / 'event-inputs.joblib', compress=0)
    joblib.dump((manifest, data, reply, owners, response_hist), root / 'aligned-inputs.joblib', compress=0)
    np.savez_compressed(root / 'correct-replay-targets.npz', teacher=exact)
    artifact_names = ['split-manifest.json', 'event-inputs.joblib', 'aligned-inputs.joblib', 'correct-replay-targets.npz']
    audit = dict(schema=SCHEMA, status='complete', inputs=contract, roles=manifest['roles'], allowed_flow_training=sum((r['split'] == 'train' and r['label'] in manifest['known'] for r in manifest['rows'])), native_train_tasks=len(details), native_query_tasks=0, native_contexts=sum((d['contexts'] for d in details)), event_pairs=int((data['pairs'] >= 0).sum()), response_teachers=int(np.isfinite(reply['teacher'][:, 0]).sum()), replay_teachers=int(np.isfinite(exact[:, 0]).sum()), learned_ancestor_reused=False, query_logs_read=False, new_online_calls=0, seconds=time.monotonic() - start, artifacts={name: dict(file=name, sha256=sha(root / name)) for name in artifact_names})
    save_json(receipt_path, audit)
    print(json.dumps({k: v for k, v in audit.items() if k not in ('inputs', 'artifacts')}), flush=True)
    return root

def load_event_inputs(root):
    root = Path(root)
    receipt = read_json(root / 'preparation-complete.json')
    if receipt['status'] != 'complete':
        raise ValueError('Fold preparation is incomplete')
    manifest, data = joblib.load(root / 'event-inputs.joblib')
    validate_split(manifest)
    validate_tensors(manifest, data)
    return (manifest, data)
