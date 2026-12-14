"""Deterministic, label-free input adaptations for baseline tuning."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import time

import numpy as np

import agentprint_skill_baseline as ap
from classic_fingerprint_suite import read_packet_events


def sample_whole_trace(times, directions, length=5000):
    if len(times) != len(directions) or len(times) == 0:
        raise ValueError('Invalid packet events')
    if np.any(np.diff(times) < 0):
        raise ValueError('Unsorted packet times')
    count = min(length, len(times))
    indexes = np.linspace(0, len(times) - 1, count, dtype=np.int64)
    assert len(np.unique(indexes)) == count
    selected = times[indexes] - times[0]
    direction = np.zeros(length, np.float32)
    directional_time = np.zeros(length, np.float32)
    iat = np.zeros(length, np.float32)
    direction[:count] = directions[indexes]
    directional_time[:count] = direction[:count] * np.log1p(selected)
    iat[1:count] = np.log1p(np.diff(selected) * 1000.)
    return dict(direction=direction, directional_time=directional_time,
                iat=iat, count=count, original_count=len(times))


def merge_time_bins(values, bins=600):
    old = values.shape[-1]
    if old % bins:
        raise ValueError('Time bins must divide original bins exactly')
    return values.reshape(*values.shape[:-1], bins, old // bins).sum(-1)


def choose_validation(candidates):
    if not candidates:
        raise ValueError('No candidates')
    # Stable list order resolves ties; no test metric is consulted.
    return max(candidates, key=lambda r: r['validation']['macro_f1'])


def one(args):
    row, folder = args
    target = Path(folder) / 'uniform-cache' / (row['id'] + '.npz')
    if not target.exists():
        t, d = read_packet_events(row)
        values = sample_whole_trace(t, d)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **values)
    with np.load(target) as a:
        return dict(id=row['id'], original_packets=int(a['original_count']),
                    selected_packets=int(a['count']), sha256=ap.sha(target))


def prepare(config):
    root = Path(config['output'])
    root.mkdir(parents=True, exist_ok=True)
    manifest = ap.read_json(config['manifest'])
    identity = dict(manifest_sha256=ap.sha(config['manifest']),
                    input_code_sha256=ap.sha(__file__),
                    packet_reader_sha256=ap.sha(Path(__file__).with_name('classic_fingerprint_suite.py')))
    contract = root / 'input-contract.json'
    if contract.exists():
        assert ap.read_json(contract) == identity
    ap.save_json(contract, identity)
    if (root / 'input-complete.json').exists():
        info = ap.read_json(root / 'input-complete.json')
        assert ap.sha(root / 'uniform-inputs.npz') == info['sha256']
        return info
    rows = [r for r in manifest['rows'] if r['label'] in manifest['known']]
    records = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=config['workers']) as pool:
        for n, item in enumerate(pool.map(one, [(r, str(root)) for r in rows], chunksize=2), 1):
            records.append(item)
            if n % 200 == 0 or n == len(rows):
                status = dict(stage='preparing_uniform_inputs', done=n, total=len(rows), seconds=time.monotonic()-start)
                ap.save_json(root / 'status.json', status)
                print(json.dumps(status), flush=True)
    values = {key: np.zeros((len(manifest['rows']), 5000), np.float32)
              for key in ['direction', 'directional_time', 'iat']}
    for i, row in enumerate(manifest['rows']):
        if row['label'] in manifest['known']:
            with np.load(root / 'uniform-cache' / (row['id'] + '.npz')) as a:
                for key in values:
                    values[key][i] = a[key]
    np.savez_compressed(root / 'uniform-inputs.npz', **values)
    info = dict(status='complete', records=records, samples=len(rows),
                sha256=ap.sha(root / 'uniform-inputs.npz'),
                semantics='Uniform packet sampling including first and last; <=5000 observations, not packet aggregation',
                labels_used_to_transform=False, query_logs_read=False)
    ap.save_json(root / 'input-complete.json', info)
    return info
