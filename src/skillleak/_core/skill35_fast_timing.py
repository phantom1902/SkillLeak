"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from tls_reassembly import assemble_segments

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
    ends = np.asarray(ends)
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
