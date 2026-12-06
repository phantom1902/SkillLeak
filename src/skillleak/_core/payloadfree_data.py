"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from balanced_skill_data import POOLED
STEPS = 128
FLOW_NAMES = ['log_upload_duration', 'log_first_reply_delay', 'log_reply_duration', 'log_wait_after_reply', 'log_request_cycle', 'log_reply_gap_p50', 'log_reply_gap_p90', 'log_reply_gap_max', 'upload_fraction', 'first_wait_fraction', 'reply_fraction', 'post_wait_fraction', 'relative_time', 'stream_progress', 'stream_first', 'stream_last', 'reply_present', 'log_stream_count', 'active_streams_fraction', 'log_gap_since_previous_event', 'log_session_duration', 'log_session_rounds', 'log_stream_rounds', 'relative_reply_end']

def bursts(times, gap=0.1):
    times = np.sort(times, kind='stable')
    if not len(times):
        return []
    cut = np.r_[0, np.flatnonzero(np.diff(times) > gap) + 1, len(times)]
    return [(times[a], times[b - 1]) for a, b in zip(cut, cut[1:])]

def encode(records):
    td = records[:, [0, 1, 3]].copy()
    td = td[np.argsort(td[:, 0], kind='stable')]
    begin, end = (td[0, 0], td[-1, 0])
    duration = max(end - begin, 1e-06)
    windows = []
    intervals = []
    streams = np.unique(td[:, 2])
    usable = []
    for stream in streams:
        part = td[td[:, 2] == stream]
        if not np.any(part[:, 1] == 0) or not np.any(part[:, 1] == 1):
            continue
        usable.append(stream)
        intervals.append((part[0, 0], part[-1, 0]))
        up = bursts(part[part[:, 1] == 0, 0])
        down = part[part[:, 1] == 1, 0]
        for j, (a, b) in enumerate(up):
            finish = up[j + 1][0] if j + 1 < len(up) else end
            reply = down[(down >= b) & (down < finish)]
            first = max(reply[0] - b, 0) if len(reply) else 0.0
            span = max(reply[-1] - reply[0], 0) if len(reply) else 0.0
            wait = max(finish - reply[-1], 0) if len(reply) and j + 1 < len(up) else 0.0
            cycle = max(finish - a, 1e-06)
            gaps = np.maximum(np.diff(reply), 0)
            q = np.quantile(gaps, [0.5, 0.9, 1.0]) if len(gaps) else np.zeros(3)
            values = np.r_[np.log1p([b - a, first, span, wait, cycle, *q]), np.array([b - a, first, span, wait]) / cycle, (a - begin) / duration, j / max(len(up) - 1, 1), float(j == 0), float(j == len(up) - 1), float(len(reply) > 0), 0.0, 0.0, 0.0, np.log1p(duration), 0.0, np.log1p(len(up)), ((reply[-1] if len(reply) else b) - begin) / duration]
            windows.append((a, finish, reply[-1] if len(reply) else np.nan, values))
    if not windows:
        raise ValueError('No direction-complete connection')
    windows.sort(key=lambda v: v[0])
    total = len(windows)
    previous = windows[0][0]
    for a, b, finish, x in windows:
        x[17] = np.log1p(len(usable))
        x[18] = sum((lo <= a <= hi for lo, hi in intervals)) / len(usable)
        x[19] = np.log1p(max(a - previous, 0))
        x[21] = np.log1p(total)
        previous = a
    parts = np.array_split(np.arange(total), min(total, STEPS))
    array = np.stack([np.mean([windows[i][3] for i in p], axis=0) for p in parts])
    x = np.zeros((STEPS, len(FLOW_NAMES)), np.float32)
    mask = np.zeros(STEPS, bool)
    x[:len(array)] = array
    mask[:len(array)] = True
    return (x, mask, windows, parts)
