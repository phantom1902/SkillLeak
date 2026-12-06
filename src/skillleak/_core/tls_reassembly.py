"""TCP reassembly and encrypted TLS record lengths; no payload decryption."""
import _release_paths
import csv, json
from pathlib import Path
import numpy as np

def assemble_segments(segments):
    if not segments:
        return ([], 0, 0)
    base = segments[0][0]
    segments = sorted([(seq - base & 4294967295, t, data) for seq, t, data in segments], key=lambda p: (p[0], p[1]))
    chunks = []
    current = bytearray()
    end = None
    gaps = 0
    duplicates = 0
    for seq, _, data in segments:
        if end is None:
            end = seq
        if seq > end:
            chunks.append(bytes(current))
            current = bytearray()
            end = seq
            gaps += 1
        overlap = max(end - seq, 0)
        duplicates += min(overlap, len(data))
        if overlap < len(data):
            current.extend(data[overlap:])
            end = seq + len(data)
    if current:
        chunks.append(bytes(current))
    return (chunks, gaps, duplicates)

def tls_records(chunks):
    result = []
    for chunk in chunks:
        pos = 0
        while pos + 5 <= len(chunk):
            content = chunk[pos]
            version = chunk[pos + 1:pos + 3]
            length = int.from_bytes(chunk[pos + 3:pos + 5], 'big')
            if content not in (20, 21, 22, 23, 24) or version not in (b'\x03\x01', b'\x03\x02', b'\x03\x03') or length > 18432:
                break
            if pos + 5 + length > len(chunk):
                break
            if content == 23:
                result.append(length)
            pos += 5 + length
    return result

def record_timing(segments):
    if not segments:
        return []
    chunks, gaps, _ = assemble_segments(segments)
    if gaps:
        return []
    base = segments[0][0]
    ordered = sorted([(seq - base & 4294967295, t, data) for seq, t, data in segments], key=lambda p: (p[0], p[1]))
    ends = []
    times = []
    end = 0
    for seq, t, data in ordered:
        if seq + len(data) > end:
            end = seq + len(data)
            ends.append(end)
            times.append(t)
    chunk = chunks[0]
    pos = 0
    records = []
    while pos + 5 <= len(chunk):
        content = chunk[pos]
        version = chunk[pos + 1:pos + 3]
        length = int.from_bytes(chunk[pos + 3:pos + 5], 'big')
        if content not in (20, 21, 22, 23, 24) or version not in (b'\x03\x01', b'\x03\x02', b'\x03\x03') or length > 18432 or (pos + 5 + length > len(chunk)):
            break
        pos += 5 + length
        if content == 23:
            records.append((times[int(np.searchsorted(ends, pos))], length))
    return records

def connection_records(row, return_timing=False):
    import dpkt
    p = Path(row['pcap_path'])
    q = json.loads(p.with_name('traffic-quality.json').read_text())
    with p.with_name('packets.tsv').open(encoding='utf-8-sig') as f:
        table = list(csv.DictReader(f, delimiter='\t'))
    streams = set(map(str, q['model_streams']))
    clients = {}
    for r in table:
        if r['tcp.stream'] in streams and q['model_host'] in r['tls.handshake.extensions_server_name'].split(','):
            clients[r['tcp.stream']] = r['ip.src'] or r['ipv6.src']
    flowmap = {}
    packets = {}
    with p.open('rb') as f:
        reader = dpkt.pcapng.Reader(f)
        for i, (t, buf) in enumerate(reader):
            r = table[i]
            stream = r['tcp.stream']
            if stream not in streams:
                continue
            conn = flowmap.setdefault(stream, len(flowmap) + 1)
            ip = dpkt.sll.SLL(buf).data if reader.datalink() == 113 else dpkt.ethernet.Ethernet(buf).data
            tcp = ip.data
            direction = 0 if (r['ip.src'] or r['ipv6.src']) == clients[stream] else 1
            if tcp.data:
                packets.setdefault((conn, direction), []).append((int(tcp.seq), t, tcp.data))
    records = {}
    diagnostics = []
    timed = {}
    for (conn, direction), segments in packets.items():
        chunks, gaps, duplicates = assemble_segments(segments)
        lengths = tls_records(chunks)
        records.setdefault(conn, {})[direction] = lengths
        if return_timing:
            timed.setdefault(conn, {})[direction] = record_timing(segments)
        diagnostics.append(dict(connection=conn, direction=direction, gaps=gaps, duplicate_bytes=duplicates, unique_tcp_bytes=sum(map(len, chunks)), tls23_records=len(lengths), tls23_bytes=sum(lengths)))
    return (records, diagnostics, timed) if return_timing else (records, diagnostics)
