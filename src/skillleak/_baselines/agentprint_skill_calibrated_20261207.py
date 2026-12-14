"""Paper-derived MTAM/RF-CNN baseline on the frozen Skill grouped folds.

Only anonymous model-service packet captures enter this baseline. Native logs,
teacher caches and SkillLeak's auxiliary scoring modules are never opened.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import struct
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_source(path, name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def freeze_sources(config):
    root = Path(config['output'])
    root.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name in ['model.py', 'parsing.py', 'preparation.py', 'training.py', 'config.py']:
        source = Path(config['source_root']) / name
        dest = root / 'source' / name
        dest.parent.mkdir(exist_ok=True)
        if dest.exists() and sha(dest) != sha(source):
            raise ValueError('Existing source snapshot differs: ' + str(dest))
        if not dest.exists():
            shutil.copy2(source, dest)
        sources[name] = dict(original=str(source), snapshot=str(dest), sha256=sha(dest))
    receipt = dict(config=config, source_files=sources, runner_sha256=sha(__file__),
                   manifest_sha256=sha(config['manifest']), folds_sha256=sha(config['folds']))
    target = root / 'run-contract.json'
    if target.exists() and read_json(target) != receipt:
        raise ValueError('Changed run contract; preserve this attempt and use a new output.')
    save_json(target, receipt)
    return receipt


def ethernet_frame(raw, linktype):
    """Normalize only capture headers; retain the IP packet byte-for-byte."""
    if linktype == 1:
        return raw
    if linktype == 113 and len(raw) >= 16:
        address, protocol, payload = raw[6:12], raw[14:16], raw[16:]
    elif linktype == 276 and len(raw) >= 20:
        address, protocol, payload = raw[12:18], raw[:2], raw[20:]
    else:
        raise ValueError('Unsupported or truncated capture link header: ' + str(linktype))
    return bytes(6) + address + protocol + payload


def iter_pcapng(path):
    """Stream EPB/PB records, retaining IP bytes and integer timestamps."""
    import dpkt.pcapng as ng
    with Path(path).open('rb') as f:
        endian = None
        interfaces = []
        while True:
            head = f.read(8)
            if not head:
                return
            if len(head) != 8:
                raise ValueError('Truncated PCAPNG block header')
            if head[:4] == b'\x0a\x0d\x0d\x0a':
                bom = f.read(4)
                endian = '<' if bom == b'\x4d\x3c\x2b\x1a' else '>' if bom == b'\x1a\x2b\x3c\x4d' else None
                if endian is None:
                    raise ValueError('Invalid PCAPNG byte order')
                length = struct.unpack(endian + 'I', head[4:])[0]
                if not 28 <= length <= 64 * 1024 * 1024:
                    raise ValueError('Invalid section length')
                block = head + bom + f.read(length - 12)
                interfaces = []
                kind = ng.PCAPNG_BT_SHB
            else:
                if endian is None:
                    raise ValueError('PCAPNG section header missing')
                kind, length = struct.unpack(endian + 'II', head)
                if not 12 <= length <= 64 * 1024 * 1024 or length % 4:
                    raise ValueError('Invalid PCAPNG block length')
                block = head + f.read(length - 8)
            if len(block) != length or struct.unpack(endian + 'I', block[-4:])[0] != length:
                raise ValueError('Broken PCAPNG block')
            if kind == ng.PCAPNG_BT_IDB:
                idb = (ng.InterfaceDescriptionBlockLE if endian == '<' else ng.InterfaceDescriptionBlock)(block)
                if idb.linktype not in (1, 113, 276):
                    raise ValueError('Unsupported capture link type: ' + str(idb.linktype))
                divisor, offset = 10**6, 0
                for opt in idb.opts:
                    if opt.code == ng.PCAPNG_OPT_IF_TSRESOL:
                        resolution = opt.data[0]
                        divisor = (2 if resolution & 128 else 10) ** (resolution & 127)
                    elif opt.code == ng.PCAPNG_OPT_IF_TSOFFSET:
                        offset = struct.unpack(endian + 'q', opt.data)[0]
                interfaces.append((divisor, offset, idb.linktype))
            elif kind in (ng.PCAPNG_BT_EPB, ng.PCAPNG_BT_PB):
                if length < 32:
                    raise ValueError('Truncated PCAPNG packet block')
                if kind == ng.PCAPNG_BT_EPB:
                    interface, high, low, captured, wire = struct.unpack(endian + 'IIIII', block[8:28])
                else:
                    interface, _, high, low, captured, wire = struct.unpack(endian + 'HHIIII', block[8:28])
                if interface >= len(interfaces) or captured > wire or 28 + captured > length - 4:
                    raise ValueError('Invalid PCAPNG packet lengths/interface')
                divisor, offset, linktype = interfaces[interface]
                stamp = offset * 10**9 + (((high << 32) | low) * 10**9 // divisor)
                yield stamp, ethernet_frame(block[28:28 + captured], linktype)


def mtam_from_events(events, start_ns, end_ns, bins=1800):
    if end_ns <= start_ns or bins < 1:
        raise ValueError('Invalid MTAM interval')
    out = np.zeros((2, 2, bins), dtype=np.uint64)
    for timestamp, direction, size in events:
        if direction not in (0, 1) or size < 0:
            raise ValueError('Invalid packet direction or length')
        if start_ns <= timestamp <= end_ns:
            slot = min((int(timestamp) - start_ns) * bins // (end_ns - start_ns), bins - 1)
            out[0, direction, slot] += 1
            out[1, direction, slot] += int(size)
    return out


def scan_model_capture(parser, path):
    """Identify the client by its SYN, including a single-peer model capture.

    The old full-ANT capture guard expected a unique participation leader.
    In a filtered client/server capture both ends necessarily participate in
    the same number of packets; this is not an ambiguous client identity.
    """
    from collections import Counter
    import ipaddress
    participation = Counter(); candidates = set(); macs = {}
    start = end = None; count = 0
    for ts, raw in parser.iter_records(path):
        start = ts if start is None else min(start, ts)
        end = ts if end is None else max(end, ts)
        packet = parser.decode_packet(ts, raw)
        if packet is None:
            continue
        count += 1
        participation.update([packet.src, packet.dst])
        macs.setdefault(packet.src, set()).add(packet.src_mac)
        if packet.tcp_flags & 2 and not packet.tcp_flags & 16:
            address = ipaddress.ip_address(packet.src)
            if any(address in net for net in parser.PRIVATE_NETS):
                candidates.add(packet.src)
    if start is None or end <= start or len(candidates) != 1:
        raise ValueError('Need a nonempty capture and one private TCP SYN initiator: ' + str(sorted(candidates)))
    endpoint = next(iter(candidates))
    evidence = parser._endpoint_evidence(candidates, participation, macs, True)
    associated = parser._associate_ipv6(endpoint, macs, evidence)
    return parser.EpisodeScan(start, end, [endpoint, *associated], evidence, {'ip_packets': count})


def prepare_one(job):
    try:
        return prepare_packet_task(job)
    except Exception as exc:
        # Dynamic source-module exceptions cannot be unpickled by Windows' parent.
        raise RuntimeError(f'{job[0]["id"]}: {type(exc).__name__}: {exc}') from None


def prepare_packet_task(job):
    row, output, bins = job
    root = Path(output)
    path = Path(row['run_dir']) / 'model-tls.pcapng'
    dest = root / 'cache' / (row['id'] + '.npy')
    marker = dest.with_suffix('.json')
    stat = path.stat()
    identity = dict(id=row['id'], source=str(path), source_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns)
    if marker.exists():
        old = read_json(marker)
        if any(old.get(k) != v for k, v in identity.items()) or not dest.exists() or sha(dest) != old['cache_sha256']:
            raise ValueError('Changed PCAP or cached MTAM: ' + row['id'])
        return old
    parser = load_source(root / 'source/parsing.py', '_agentprint_frozen_parser')
    if not hasattr(parser, '_classic_iterator'):
        parser._classic_iterator = parser.iter_records
        def read_capture(p):
            with Path(p).open('rb') as stream:
                magic = stream.read(4)
            return iter_pcapng(p) if magic == b'\x0a\x0d\x0d\x0a' else parser._classic_iterator(p)
        parser.iter_records = read_capture
    scan = scan_model_capture(parser, path)
    def events():
        for ts, raw in parser.iter_records(path):
            packet = parser.decode_packet(ts, raw)
            if packet is not None:
                orientation = parser.direction(packet, scan.runtime_endpoints)
                if orientation is not None:
                    yield ts, orientation, packet.ip_length
    values = mtam_from_events(events(), scan.start_ns, scan.end_ns, bins)
    if values[0].sum() == 0:
        raise ValueError('Empty MTAM: ' + row['id'])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.tmp')
    with tmp.open('wb') as f:
        np.save(f, values, allow_pickle=False)
    tmp.replace(dest)
    receipt = dict(identity, source_sha256=sha(path), cache_sha256=sha(dest),
                   start_ns=scan.start_ns, end_ns=scan.end_ns,
                   packets_by_direction=values[0].sum(axis=1).astype(int).tolist(),
                   ip_bytes_by_direction=values[1].sum(axis=1).astype(int).tolist(),
                   query_logs_read=False, input='model-service IP packets; no TLS/teacher cache')
    save_json(marker, receipt)
    return receipt


def role_indices(manifest, split, fold):
    if fold not in range(5):
        raise ValueError('Invalid fold')
    if set(r['id'] for r in manifest['rows']) != set(split['bucket_by_id']):
        raise ValueError('Fold assignment does not cover the original manifest')
    if sorted(split['known']) != sorted(manifest['known']) or sorted(split['unseen']) != sorted(manifest['unseen']):
        raise ValueError('Seen/unseen definitions changed')
    known = set(manifest['known'])
    result = {k: [] for k in ['train', 'validation', 'test']}
    owners = {}
    for i, row in enumerate(manifest['rows']):
        bucket = split['bucket_by_id'][row['id']]
        role = 'test' if bucket == fold else 'validation' if bucket == (fold + 1) % 5 else 'train'
        for key, value in [('component', split['component_by_id'][row['id']]), ('prompt', row['prompt_sha256']), ('fixture', row['fixture_sha256'])]:
            group = (row['label'], key, value)
            if owners.setdefault(group, role) != role:
                raise ValueError('Group crosses fold roles: ' + str(group))
        if row['label'] in known:
            result[role].append(i)
    return tuple(np.asarray(result[k], dtype=np.int64) for k in ['train', 'validation', 'test'])


def predict_candidates(scores, candidates):
    candidates = np.asarray(candidates)
    return candidates[np.asarray(scores)[:, candidates].argmax(axis=1)]


def prepare(config):
    if config.get("prepared_cache_source"):
        root = Path(config["output"]); freeze_sources(config)
        source = Path(config["prepared_cache_source"])
        meta = read_json(source / "preparation-complete.json")
        if sha(source / "mtam.npy") != meta["features_sha256"]:
            raise ValueError("Reusable MTAM cache hash differs")
        if not (root / "mtam.npy").exists():
            os.link(source / "mtam.npy", root / "mtam.npy")
        save_json(root / "preparation-complete.json", dict(meta, reused_from=str(source), no_reextraction=True))
        return meta
    root = Path(config['output'])
    receipt = freeze_sources(config)
    manifest, splits = read_json(config['manifest']), read_json(config['folds'])
    for fold in range(5):
        role_indices(manifest, splits, fold)
    rows = [r for r in manifest['rows'] if r['label'] in manifest['known']]
    start = time.monotonic()
    summaries = []
    jobs = [(r, str(root), config['bins']) for r in rows]
    with ProcessPoolExecutor(max_workers=config['workers']) as pool:
        for n, row in enumerate(pool.map(prepare_one, jobs, chunksize=2), 1):
            summaries.append(row)
            if n % 25 == 0 or n == len(rows):
                status = dict(stage='prepare', completed=n, total=len(rows), seconds=time.monotonic() - start)
                save_json(root / 'status.json', status)
                print(json.dumps(status), flush=True)
    index = dict(rows=summaries, ids=[r['id'] for r in rows], classes=manifest['known'],
                 contract_sha256=signature(receipt), query_logs_read=False)
    save_json(root / 'cache-index.json', index)
    cache = root / 'mtam.npy'
    if not cache.exists():
        tmp = cache.with_name(cache.name + '.tmp')
        x = np.lib.format.open_memmap(tmp, mode='w+', shape=(len(manifest['rows']), 2, 2, config['bins']), dtype=np.uint64)
        x[:] = 0
        for i, row in enumerate(manifest['rows']):
            if row['label'] in manifest['known']:
                x[i] = np.load(root / 'cache' / (row['id'] + '.npy'), allow_pickle=False)
        x.flush()
        del x
        tmp.replace(cache)
    completion = dict(status='complete', samples=len(rows), all_manifest_rows=len(manifest['rows']),
                      features_sha256=sha(cache), index_sha256=sha(root / 'cache-index.json'),
                      schema='uint64[N,2,2,1800]; unseen rows unpopulated', seconds=time.monotonic() - start)
    save_json(root / 'preparation-complete.json', completion)
    return completion


def metrics(truth, pred, candidates):
    from sklearn.metrics import f1_score, confusion_matrix
    truth, pred = np.asarray(truth), np.asarray(pred)
    return dict(n=len(truth), correct=int((truth == pred).sum()), accuracy=float((truth == pred).mean()),
                macro_f1=float(f1_score(truth, pred, labels=candidates, average='macro', zero_division=0)),
                confusion=confusion_matrix(truth, pred, labels=candidates).tolist())


@contextmanager
def gpu_lock(path):
    import msvcrt
    with Path(path).open('a+b') as f:
        if Path(path).stat().st_size == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def make_model(config, classes):
    module = load_source(Path(config['output']) / 'source/model.py', '_agentprint_frozen_model')
    # Only the task-specific output dimension changes, as in the old getRF.
    return module.RF(module.make_layers(module.cfg['N'] + [len(classes)]), num_classes=len(classes))


def torch_save(path, value):
    import torch
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp); tmp.replace(path)


def setup_torch(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def evaluate(net, x, truth, classes, batch_size):
    import torch
    net.eval(); outputs = []; losses = []
    mapped = np.searchsorted(classes, truth)
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            logits = net(x[start:start + batch_size])
            target = torch.as_tensor(mapped[start:start + batch_size], device='cuda')
            losses.append(float(torch.nn.functional.cross_entropy(logits, target, reduction='sum')))
            outputs.append(logits.cpu().numpy())
    scores = np.concatenate(outputs)
    result = metrics(truth, classes[scores.argmax(1)], classes)
    result['loss'] = sum(losses) / len(x)
    return result, scores


def transform_values(x, name):
    values = np.asarray(x, dtype=np.float32).copy()
    if name == 'log1p':
        np.log1p(values, out=values)
    elif name != 'raw':
        raise ValueError('Unsupported input transform')
    return values


def fit_one(config, manifest, split, cache, fold, transform):
    import torch
    root = Path(config['output']) / f'fold{fold}' / transform
    root.mkdir(parents=True, exist_ok=True)
    classes = np.asarray(sorted(manifest['known']))
    train, val, _ = role_indices(manifest, split, fold)
    labels = np.asarray([r['label'] for r in manifest['rows']])
    contract = dict(run_contract=sha(Path(config['output']) / 'run-contract.json'), fold=fold,
                    transform=transform, classes=classes.tolist(), train=train.tolist(), validation=val.tolist())
    if (root / 'contract.json').exists() and read_json(root / 'contract.json') != contract:
        raise ValueError('Training identity changed')
    save_json(root / 'contract.json', contract)
    if (root / 'result.json').exists():
        return read_json(root / 'result.json')
    setup_torch(config['seed'])
    settings = config['training']; batch_size = settings['batch_size']
    x = torch.from_numpy(transform_values(cache[train], transform)).to('cuda')
    v = torch.from_numpy(transform_values(cache[val], transform)).to('cuda')
    y = torch.as_tensor(np.searchsorted(classes, labels[train]), device='cuda')
    net = make_model(config, classes).cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.3, patience=8, min_lr=1e-6)
    generator = torch.Generator().manual_seed(config['seed'])
    first_epoch, best_f1, best_epoch, best_validation = 0, -1., -1, None
    last = root / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['contract'] != contract:
            raise ValueError('Resume contract changed')
        net.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.cuda()
        scheduler.load_state_dict(saved['scheduler'])
        first_epoch = saved['epoch'] + 1
        best_f1, best_epoch, best_validation = saved['best_f1'], saved['best_epoch'], saved['best_validation']
        torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng']); random.setstate(saved['python_rng']); generator.set_state(saved['generator_rng'])
        log = root / 'metrics.jsonl'
        if log.exists():
            old = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
            valid = [r for r in old if r['epoch'] < first_epoch]
            if len(old) != len(valid):
                shutil.copy2(log, root / f'metrics-before-resume-{time.time_ns()}.jsonl')
                log.write_text(''.join(json.dumps(r) + '\n' for r in valid))
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    stop_epoch = first_epoch
    for epoch in range(first_epoch, settings['maximum_epochs']):
        if epoch >= settings['epochs'] and epoch - 1 - best_epoch >= settings['convergence_patience']:
            break
        tick = time.monotonic()
        lr = optimizer.param_groups[0]['lr']
        net.train(); total_loss = 0.; correct = 0
        order = torch.randperm(len(train), generator=generator)
        for start in range(0, len(train), batch_size):
            indices = order[start:start + batch_size].cuda()
            optimizer.zero_grad(set_to_none=True)
            logits = net(x[indices]); loss = torch.nn.functional.cross_entropy(logits, y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward(); optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            correct += int((logits.argmax(1) == y[indices]).sum())
        validation, _ = evaluate(net, v, labels[val], classes, batch_size)
        scheduler.step(validation['macro_f1'])
        improved = validation['macro_f1'] > best_f1
        if improved:
            best_f1, best_epoch, best_validation = validation['macro_f1'], epoch, validation
            torch_save(root / 'best.pt', dict(model=net.state_dict(), epoch=epoch, validation=validation, contract=contract))
        row = dict(epoch=epoch, fold=fold, transform=transform, train_loss=total_loss / len(train),
                   train_accuracy=correct / len(train), val_loss=validation['loss'], val_accuracy=validation['accuracy'],
                   val_macro_f1=validation['macro_f1'], best_epoch=best_epoch, learning_rate=lr,
                   seconds=time.monotonic() - tick, gpu_peak_bytes=torch.cuda.max_memory_allocated())
        torch_save(last, dict(model=net.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                   best_f1=best_f1, best_epoch=best_epoch, best_validation=best_validation, contract=contract, scheduler=scheduler.state_dict(),
                   torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                   numpy_rng=np.random.get_state(), python_rng=random.getstate(), generator_rng=generator.get_state()))
        with (root / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        save_json(Path(config['output']) / 'status.json', dict(stage='training', **row))
        print(json.dumps(row), flush=True)
        stop_epoch = epoch + 1
    result = dict(status='complete', best_epoch=best_epoch, validation=best_validation,
                  checkpoint=str(root / 'best.pt'), checkpoint_sha256=sha(root / 'best.pt'),
                  last_checkpoint=str(last), transform=transform, fold=fold,
                  epochs=stop_epoch, maximum_epochs=settings['maximum_epochs'],
                  stop_reason='validation_patience' if stop_epoch < settings['maximum_epochs'] else 'maximum_budget',
                  elapsed_seconds=time.monotonic() - started)
    save_json(root / 'result.json', result)
    del net, optimizer, x, y, v
    torch.cuda.empty_cache()
    return result


def score_fold(config, manifest, split, cache, fold, fits):
    import torch
    root = Path(config['output']) / f'fold{fold}'
    # The authorized run fixes log1p; validation selects the checkpoint only.
    chosen = max(fits, key=lambda r: r['validation']['macro_f1'])
    selection = dict(fold=fold, criterion='validation_macro_f1 checkpoint; fixed preprocessing',
                     selected_transform=chosen['transform'], candidates=fits)
    save_json(root / 'selection.json', selection)
    setup_torch(config['seed'])
    classes = np.asarray(sorted(manifest['known']))
    _, _, test = role_indices(manifest, split, fold)
    labels = np.asarray([r['label'] for r in manifest['rows']])
    saved = torch.load(chosen['checkpoint'], map_location='cpu', weights_only=False)
    net = make_model(config, classes).cuda(); net.load_state_dict(saved['model'])
    x = torch.from_numpy(transform_values(cache[test], chosen['transform'])).cuda()
    summary, scores = evaluate(net, x, labels[test], classes, config['training']['batch_size'])
    # A fresh model reload must reproduce frozen outputs.
    replay = make_model(config, classes).cuda(); replay.load_state_dict(saved['model'])
    _, again = evaluate(replay, x, labels[test], classes, config['training']['batch_size'])
    np.testing.assert_array_equal(scores, again)
    np.savez_compressed(root / 'predictions.npz', indices=test, ids=np.asarray([manifest['rows'][i]['id'] for i in test]),
                        labels=labels[test], candidates=classes, scores=scores, predictions=classes[scores.argmax(1)])
    result = dict(summary, fold=fold, transform=chosen['transform'], best_epoch=chosen['best_epoch'],
                  checkpoint_sha256=chosen['checkpoint_sha256'], reload_scores_exact=True,
                  prediction_sha256=sha(root / 'predictions.npz'))
    save_json(root / 'test-result.json', result)
    print('FOLD_COMPLETE ' + json.dumps({k: v for k, v in result.items() if k != 'confusion'}), flush=True)
    del net, replay, x
    torch.cuda.empty_cache()
    return result
