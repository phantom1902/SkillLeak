"""Grouped paper baselines using frozen author features and network ports."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import agentprint_skill_baseline as ap
from classic_fingerprint_models import DF, VarCNN


def kfp_source(root):
    source = Path(root) / 'kfp/RF_fextract.py'
    text = source.read_text().replace('xrange(', 'range(').replace('iterator.next()', 'next(iterator)')
    ns = {'__name__': '_kfp_author_features'}
    exec(compile(text, str(source), 'exec'), ns)
    original = ns['TOTAL_FEATURES']
    def fast_per_second(trace):
        values = np.asarray([p[0] for p in ns['get_pkt_list'](trace)])
        counts = np.searchsorted(values, np.arange(1, math.ceil(values[-1]) + 1), side='right')
        per_second = np.diff(counts, prepend=0).tolist()
        return float(np.mean(per_second)), float(np.std(per_second)), float(np.percentile(per_second, 50)), min(per_second), max(per_second), per_second
    return ns, original, fast_per_second


def read_packet_events(row):
    folder = Path(row['run_dir'])
    selection = ap.read_json(folder / 'model-traffic-selection.json')
    streams = set(map(str, selection['raw_tcp_streams']))
    source = folder / 'packets.tsv'; addresses = {}; times = []; directions = []
    with source.open(encoding='utf-8-sig', newline='') as f:
        for packet in csv.DictReader(f, delimiter='\t'):
            if packet['tcp.stream'] not in streams:
                continue
            src = packet['ip.src'] or packet['ipv6.src']; dst = packet['ip.dst'] or packet['ipv6.dst']
            if not src or not dst:
                continue
            for address in [src, dst]:
                if address not in addresses:
                    value = ipaddress.ip_address(address)
                    addresses[address] = any(value in net for net in [ipaddress.ip_network('10.0.0.0/8'), ipaddress.ip_network('172.16.0.0/12'), ipaddress.ip_network('192.168.0.0/16')])
            if addresses[src] == addresses[dst]:
                raise ValueError('Ambiguous model capture endpoint: ' + row['id'])
            seconds, _, fraction = packet['frame.time_epoch'].partition('.')
            times.append(int(seconds) * 10**9 + int(fraction.ljust(9, '0')[:9]))
            directions.append(1 if addresses[src] else -1)
    if len(times) != selection['packet_count']:
        raise ValueError('Packet count differs from archived model selection: ' + row['id'])
    order = np.argsort(times, kind='stable'); times = np.asarray(times, dtype=np.int64)[order]
    directions = np.asarray(directions, dtype=np.int8)[order]
    return (times - times[0]) / 1e9, directions


def prepare_task(args):
    row, config = args; root = Path(config['output']); target = root / 'packet-cache' / (row['id'] + '.npz')
    if target.exists():
        with np.load(target) as a:
            return dict(id=row['id'], n=int(a['count']), truncated=bool(int(a['count']) > 5000), sha256=ap.sha(target))
    t, d = read_packet_events(row)
    # Confirm the exact input scope agrees with the already checked baseline.
    old = ap.read_json(Path(config['agentprint_cache']) / 'cache' / (row['id'] + '.json'))
    if len(t) != sum(old['packets_by_direction']):
        raise ValueError('Packet scope differs from AgentPrint: ' + row['id'])
    x = np.zeros(5000, np.float32); x[:min(len(d), 5000)] = d[:5000]
    ts = np.zeros(5000, np.float32); ts[:min(len(t), 5000)] = t[:5000]
    iat = np.zeros_like(ts); iat[1:] = ts[1:] - ts[:-1]
    n = len(d); incoming = int((d < 0).sum()); outgoing = n - incoming
    meta = np.array([n, incoming, outgoing, incoming / n, outgoing / n, t[-1], t[-1] / n], np.float32)
    trace = [f'{timestamp:.9f} {int(direction)}' for timestamp, direction in zip(t, d)]
    ns, feature, fast = kfp_source(config['author_sources']); ns['number_per_sec'] = fast
    kfp = np.asarray(feature(trace), np.float64)
    if kfp.shape != (175,) or not np.isfinite(kfp).all():
        raise ValueError('Invalid author k-FP features')
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, direction=x, directional_time=x * ts, iat=iat, metadata=meta, kfp=kfp, count=n)
    return dict(id=row['id'], n=n, truncated=n > 5000, sha256=ap.sha(target))


def prepare(config):
    root = Path(config['output']); root.mkdir(parents=True, exist_ok=True)
    manifest = ap.read_json(config['manifest']); split = ap.read_json(config['folds'])
    contract = dict(config=config, runner_sha256=ap.sha(__file__), model_sha256=ap.sha(Path(__file__).with_name('classic_fingerprint_models.py')),
                    manifest_sha256=ap.sha(config['manifest']), folds_sha256=ap.sha(config['folds']), sources=ap.read_json(config['source_manifest']))
    if (root / 'contract.json').exists() and ap.read_json(root / 'contract.json') != contract:
        raise ValueError('Existing attempt contract changed')
    ap.save_json(root / 'contract.json', contract)
    if (root / 'preparation-complete.json').exists():
        return
    if config.get('prepared_cache_source'):
        source = Path(config['prepared_cache_source']);meta=ap.read_json(source/'preparation-complete.json')
        if ap.sha(source/'inputs.npz')!=meta['cache_sha256']:raise ValueError('Reusable input cache differs')
        os.link(source/'inputs.npz',root/'inputs.npz')
        ap.save_json(root/'preparation-complete.json',dict(meta,reused_from=str(source)))
        return
    known_rows = [r for r in manifest['rows'] if r['label'] in manifest['known']]
    started = time.monotonic(); rows = []
    with ProcessPoolExecutor(max_workers=config['workers']) as pool:
        for n, info in enumerate(pool.map(prepare_task, [(r, config) for r in known_rows], chunksize=2), 1):
            rows.append(info)
            if n % 100 == 0 or n == len(known_rows):
                status = dict(stage='prepare', completed=n, total=len(known_rows), seconds=time.monotonic() - started)
                ap.save_json(root / 'status.json', status); print(json.dumps(status), flush=True)
    keys = ['direction', 'directional_time', 'iat', 'metadata', 'kfp']
    values = {k: np.zeros((len(manifest['rows']), 175 if k == 'kfp' else 7 if k == 'metadata' else 5000), np.float32 if k != 'kfp' else np.float64) for k in keys}
    for i, row in enumerate(manifest['rows']):
        if row['label'] in manifest['known']:
            with np.load(root / 'packet-cache' / (row['id'] + '.npz')) as a:
                for key in keys: values[key][i] = a[key]
    np.savez_compressed(root / 'inputs.npz', **values)
    ap.save_json(root / 'preparation-complete.json', dict(status='complete', rows=rows, tasks=len(rows),
          truncated_tasks=sum(r['truncated'] for r in rows), cache_sha256=ap.sha(root / 'inputs.npz'), query_logs_read=False))


def evaluate(model, x, metadata, labels, classes, batch=64):
    model.eval(); scores = []; loss = 0.
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            a = torch.as_tensor(x[i:i + batch], device='cuda'); b = torch.as_tensor(metadata[i:i + batch], device='cuda')
            z = model(a, b); target = torch.as_tensor(np.searchsorted(classes, labels[i:i + batch]), device='cuda')
            loss += float(nn.functional.cross_entropy(z, target, reduction='sum'))
            scores.append(z.cpu().numpy())
    scores = np.concatenate(scores); metric = ap.metrics(labels, classes[scores.argmax(1)], classes); metric['loss'] = loss / len(x)
    return metric, scores


def fit_network(config, data, manifest, split, fold, kind):
    root = Path(config['output']) / kind / f'fold{fold}'; root.mkdir(parents=True, exist_ok=True)
    if (root / 'complete.json').exists(): return ap.read_json(root / 'complete.json')
    classes = np.asarray(sorted(manifest['known'])); labels = np.asarray([r['label'] for r in manifest['rows']])
    train, val, test = ap.role_indices(manifest, split, fold)
    variant = 'direction' if kind in ['df', 'varcnn-direction'] else 'directional_time' if kind == 'tiktok' else 'iat'
    sequence = data[variant]
    scaler = StandardScaler().fit(data['metadata'][train]); metadata = scaler.transform(data['metadata']).astype(np.float32)
    batch = 32 if kind in ['df', 'tiktok'] else 50
    is_var = kind.startswith('varcnn')
    patience, maximum, minimum = (10, 150, 30) if is_var else (25, 150, 60)
    ap.setup_torch(config['seed']); model = (VarCNN(len(classes)) if is_var else DF(len(classes), tiktok=kind == 'tiktok')).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=.001) if is_var else torch.optim.Adamax(model.parameters(), lr=.002, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=math.sqrt(.1), patience=5, min_lr=1e-5) if is_var else None
    gen = torch.Generator().manual_seed(config['seed']); first = 0; best = -1.; best_epoch = -1
    if (root / 'last.pt').exists():
        old = torch.load(root / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(old['model']); opt.load_state_dict(old['optimizer']); first = old['epoch'] + 1
        for state in opt.state.values():
            for k, v in state.items():
                if torch.is_tensor(v): state[k] = v.cuda()
        if scheduler: scheduler.load_state_dict(old['scheduler'])
        best, best_epoch = old['best'], old['best_epoch']; torch.set_rng_state(old['rng']);torch.cuda.set_rng_state_all(old['cuda_rng']);gen.set_state(old['generator'])
    train_y = torch.as_tensor(np.searchsorted(classes, labels[train]), device='cuda')
    xtrain = torch.as_tensor(sequence[train], device='cuda'); mtrain = torch.as_tensor(metadata[train], device='cuda')
    for epoch in range(first, maximum):
        if epoch >= minimum and epoch - 1 - best_epoch >= patience: break
        tick = time.monotonic(); model.train(); order = torch.randperm(len(train), generator=gen).numpy()
        # Merge a singleton tail into the previous batch for dense BatchNorm.
        batches = [order[i:i + batch] for i in range(0, len(order), batch)]
        if len(batches[-1]) == 1: batches[-2] = np.concatenate([batches[-2], batches.pop()])
        total = 0.; correct = 0
        for indices in batches:
            ii = torch.as_tensor(indices, device='cuda'); opt.zero_grad(set_to_none=True)
            z = model(xtrain[ii], mtrain[ii]); loss = nn.functional.cross_entropy(z, train_y[ii])
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward(); opt.step();total += float(loss.detach()) * len(ii);correct += int((z.argmax(1) == train_y[ii]).sum())
        validation, _ = evaluate(model, sequence[val], metadata[val], labels[val], classes)
        if validation['macro_f1'] > best:
            best, best_epoch = validation['macro_f1'], epoch
            ap.torch_save(root / 'best.pt', dict(model=model.state_dict(), metadata_scaler=scaler, epoch=epoch, validation=validation, classes=classes,
                method=kind, train_indices=train, val_indices=val, source_contract_sha256=ap.sha(Path(config['output']) / 'contract.json')))
        if scheduler: scheduler.step(validation['macro_f1'])
        row = dict(method=kind, fold=fold, epoch=epoch, train_loss=total / len(train), train_accuracy=correct / len(train),
            val_accuracy=validation['accuracy'], val_macro_f1=validation['macro_f1'], val_loss=validation['loss'], best_epoch=best_epoch,
            lr=opt.param_groups[0]['lr'], seconds=time.monotonic() - tick)
        ap.torch_save(root / 'last.pt', dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
            epoch=epoch,best=best,best_epoch=best_epoch,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),generator=gen.get_state()))
        with (root / 'metrics.jsonl').open('a', encoding='utf-8') as f: f.write(json.dumps(row) + '\n')
        ap.save_json(Path(config['output']) / 'status.json', dict(stage='training', **row))
        if epoch % 10 == 0: print(json.dumps(row), flush=True)
    saved = torch.load(root / 'best.pt', map_location='cpu', weights_only=False); model.load_state_dict(saved['model'])
    test_metrics, scores = evaluate(model, sequence[test], metadata[test], labels[test], classes)
    model.load_state_dict(torch.load(root / 'best.pt', map_location='cpu', weights_only=False)['model'])
    _, replay = evaluate(model, sequence[test], metadata[test], labels[test], classes)
    np.testing.assert_array_equal(scores, replay)
    np.savez_compressed(root / 'predictions.npz', indices=test, ids=np.asarray([manifest['rows'][i]['id'] for i in test]),
        labels=labels[test], candidates=classes, scores=scores, predictions=classes[scores.argmax(1)])
    result = dict(status='complete', method=kind, fold=fold, best_epoch=saved['epoch'], metric=test_metrics,
                  checkpoint_sha256=ap.sha(root / 'best.pt'), reload_exact=True)
    ap.save_json(root / 'complete.json', result); print('FOLD_COMPLETE ' + json.dumps({k:v for k,v in result.items() if k!='metric'}), flush=True)
    del model, opt, xtrain, mtrain, train_y; torch.cuda.empty_cache()
    return result


def kfp(config, data, manifest, split):
    root = Path(config['output']) / 'kfp';classes = np.asarray(sorted(manifest['known']))
    labels = np.asarray([r['label'] for r in manifest['rows']])
    for fold in range(5):
        dest = root / f'fold{fold}';dest.mkdir(parents=True, exist_ok=True)
        if (dest / 'complete.json').exists(): continue
        train, val, test = ap.role_indices(manifest, split, fold)
        model = RandomForestClassifier(n_estimators=1000, n_jobs=3, oob_score=True, random_state=config['seed'], max_features='sqrt')
        model.fit(data['kfp'][train], labels[train]);scores = model.predict_proba(data['kfp'][test])
        joblib.dump(model, dest / 'model.joblib', compress=3)
        np.testing.assert_array_equal(scores, joblib.load(dest / 'model.joblib').predict_proba(data['kfp'][test]))
        np.savez_compressed(dest / 'predictions.npz', indices=test, ids=np.asarray([manifest['rows'][i]['id'] for i in test]), labels=labels[test], candidates=classes, scores=scores, predictions=model.classes_[scores.argmax(1)])
        ap.save_json(dest / 'complete.json', dict(status='complete',method='kfp',fold=fold,metric=ap.metrics(labels[test],model.classes_[scores.argmax(1)],classes),reload_exact=True,model_sha256=ap.sha(dest / 'model.joblib')))
        print('KFP_FOLD_COMPLETE '+str(fold),flush=True)
