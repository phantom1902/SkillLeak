"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from pathlib import Path
import csv, hashlib, json, shutil, subprocess, time
import numpy as np
from scipy.sparse import csr_matrix
from prepare_balanced_skill_records import structural
from skill35_fast_timing import record_timing
from extract_skill35_responses import groups
from prepare_acisp_reply_supervision import response_features
from interaction_execution_data import encode as interaction_encode
from prepare_interaction_history import flow_history
from prepare_interaction_record_histograms import features as event_histogram

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def metadata(pcap, cache, model_hosts):
    """Generate sidecars from the PCAP itself using an explicit model-host scope."""
    pcap = Path(pcap)
    dest = Path(cache) / sha(pcap)
    dest.mkdir(parents=True, exist_ok=True)
    local = dest / 'raw.pcapng'
    table = dest / 'packets.tsv'
    quality = dest / 'traffic-quality.json'
    if not local.exists():
        shutil.copy2(pcap, local)
    expected = sorted(set(model_hosts))
    marker = dest / 'extraction-scope.json'
    if marker.exists() and json.loads(marker.read_text())['model_hosts'] != expected:
        raise ValueError('Cached PCAP host scope differs; use separate cache')
    if not table.exists() or not marker.exists():
        exe = shutil.which('tshark')
        if not exe:
            raise RuntimeError('tshark executable missing')
        fields = ['frame.number', 'frame.time_epoch', 'frame.len', 'ip.src', 'ip.dst', 'ipv6.src', 'ipv6.dst', 'tcp.stream', 'tcp.srcport', 'tcp.dstport', 'tcp.len', 'tls.handshake.extensions_server_name', 'dns.qry.name', 'tcp.analysis.retransmission', 'tcp.flags.reset']
        command = [exe, '-r', str(local), '-T', 'fields', '-E', 'header=y', '-E', 'separator=/t', '-E', 'quote=n']
        for field in fields:
            command.extend(['-e', field])
        temporary = table.with_suffix('.incomplete')
        with temporary.open('w', encoding='utf8', newline='') as f:
            result = subprocess.run(command, stdout=f, stderr=subprocess.PIPE, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError('tshark failed: ' + result.stderr[-1000:])
        temporary.replace(table)
    with table.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    streams = set()
    for row in rows:
        names = row.get('tls.handshake.extensions_server_name', '').split(',')
        if set(names).intersection(expected):
            streams.add(row['tcp.stream'])
    if not streams:
        raise ValueError('No TLS model connection with frozen host scope')
    canonical = expected[0]
    for row in rows:
        if row['tcp.stream'] in streams and set(row.get('tls.handshake.extensions_server_name', '').split(',')).intersection(expected):
            row['tls.handshake.extensions_server_name'] = canonical
    with table.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
    quality.write_text(json.dumps(dict(model_host=canonical, model_streams=sorted(streams), packet_count=len(rows)), indent=2) + '\n', encoding='utf8')
    marker.write_text(json.dumps(dict(model_hosts=expected, pcap_sha256=sha(pcap), native_logs_read=False), indent=2) + '\n', encoding='utf8')
    return local

def records_from_pcap(pcap, cache=None, model_hosts=None):
    pcap = Path(pcap)
    if cache is not None:
        if not model_hosts:
            raise ValueError('Explicit frozen model hosts required for new metadata')
        pcap = metadata(pcap, cache, model_hosts)
    elif not pcap.with_name('traffic-quality.json').exists():
        raise ValueError('PCAP needs metadata cache and explicit model hosts')
    structural.record_timing = record_timing
    raw, diagnostics, timed = structural.connection_records({'pcap_path': str(pcap)}, True)
    if any((d['gaps'] for d in diagnostics)):
        raise ValueError('Incomplete model TCP stream')
    streams = []
    for conn in raw:
        r = np.asarray(sorted([(t, d, n) for d in (0, 1) for t, n in timed[conn].get(d, [])], key=lambda x: x[0]), float)
        if len(r) and np.any(r[:, 1] == 0) and np.any(r[:, 1] == 1):
            streams.append((conn, r))
    if not streams:
        raise ValueError('No bidirectional model TLS records')
    streams.sort(key=lambda value: value[1][0, 0])
    records = np.concatenate([np.c_[r, np.full(len(r), i)] for i, (_, r) in enumerate(streams)])
    return (records, diagnostics)

def features_from_records(records):
    """Exactly the frozen115-wide event map plus Precise reply observations."""
    x, mask = interaction_encode(records)
    x = np.concatenate([x, flow_history(records)], axis=1)
    hist, hm = event_histogram(records)
    np.testing.assert_array_equal(mask, hm)
    pieces = []
    hist_indices = []
    hist_values = []
    ptr = [0]
    for stream in np.unique(records[:, 3]):
        r = records[records[:, 3] == stream]
        upload = groups(r[r[:, 1] == 0][:, [0, 2]], 0.1)
        down = r[r[:, 1] == 1][:, [0, 2]]
        down = down[np.argsort(down[:, 0], kind='stable')]
        for j, (a, b) in enumerate(zip(upload, upload[1:])):
            reply = down[(down[:, 0] >= a[1]) & (down[:, 0] < b[0])]
            if not len(reply):
                continue
            global_, sequence, mass = response_features(reply)
            pieces.append(dict(response_global=global_, response_sequence=sequence, response_mass=mass, response_growth=b[2] - a[2], response_stream=stream, response_turn=j))
            bins, count = np.unique(reply[:, 1].astype(int), return_counts=True)
            hist_indices.extend(bins)
            hist_values.extend(count)
            ptr.append(len(hist_indices))
    if not pieces:
        raise ValueError('No response followed by another upload for length measurement')
    reply = {k: np.stack([v[k] for v in pieces]) for k in pieces[0]}
    reply['teacher'] = np.full((len(pieces), 20), np.nan)
    sparse = csr_matrix((np.asarray(hist_values, np.float32), np.asarray(hist_indices, np.int32), np.asarray(ptr)), shape=(len(pieces), 18433))
    assert x.shape == (128, 115) and hist.shape == (128, 640) and np.isfinite(x).all()
    np.testing.assert_allclose(sparse @ np.arange(18433), reply['response_mass'])
    return (dict(flow_x=x[None], flow_mask=mask[None], native_x=np.zeros((1, 128, 45), np.float32), native_mask=np.zeros((1, 128), bool), pairs=np.full((1, 128), -1, np.int32)), reply, sparse, np.sqrt(hist)[None])

def extract(pcap, cache=None, model_hosts=None):
    start = time.perf_counter()
    records, diagnostics = records_from_pcap(pcap, cache, model_hosts)
    parse = time.perf_counter() - start
    start = time.perf_counter()
    data, reply, hist, event_hist = features_from_records(records)
    return (data, reply, hist, event_hist, dict(pcap_parse_seconds=parse, feature_seconds=time.perf_counter() - start, tls_records=len(records), connections=len(np.unique(records[:, 3])), responses=len(reply['response_mass']), query_logs_read=False, diagnostics=diagnostics))
