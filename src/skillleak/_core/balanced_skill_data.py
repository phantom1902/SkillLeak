"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from collections import OrderedDict
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from pooled_skill_data import ROOT as POOLED
from extract_skill35_responses import groups

def native_messages(path):
    messages = OrderedDict()
    results = {}
    for line in Path(path).read_text('utf8').splitlines():
        e = json.loads(line)
        m = e.get('message', {})
        content = m.get('content', []) if isinstance(m, dict) else []
        if not isinstance(content, list):
            continue
        stamp = e.get('timestamp')
        time = datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp() if stamp else None
        if e.get('type') == 'assistant' and m.get('id'):
            key = (e.get('sessionId'), m['id'])
            entry = messages.setdefault(key, dict(blocks={}, times=[], context=e.get('sessionId')))
            if time is not None:
                entry['times'].append(time)
            for b in content:
                if isinstance(b, dict):
                    entry['blocks'][json.dumps(b, sort_keys=True, ensure_ascii=False)] = b
        elif e.get('type') == 'user':
            for b in content:
                if isinstance(b, dict) and b.get('type') == 'tool_result':
                    results[b['tool_use_id']] = dict(block=b, time=time)
    return (list(messages.values()), results)

def bytes_json(value):
    return len(json.dumps(value, ensure_ascii=False).encode('utf8'))

def align_targets(cache, path):
    """Associate each original assistant reply with one observed TLS interval."""
    messages, results = native_messages(path)
    windows = []
    for stream in np.unique(cache['records'][:, 3]).astype(int):
        r = cache['records'][cache['records'][:, 3] == stream, :3]
        upload = groups(r[r[:, 1] == 0][:, [0, 2]], 0.1)
        down = r[r[:, 1] == 1]
        for j, (a, b) in enumerate(zip(upload, upload[1:])):
            part = down[(down[:, 0] >= a[1]) & (down[:, 0] < b[0])]
            if len(part):
                windows.append((stream, j, a[0], b[0], part[-1, 0]))
    owner = {(s, t): i for i, (s, t) in enumerate(zip(cache['response_stream'], cache['response_turn']))}
    candidates = []
    for mi, m in enumerate(messages):
        if not m['times']:
            continue
        start, end = (min(m['times']), max(m['times']))
        for stream, turn, lo, hi, finish in windows:
            if lo - 0.05 <= start and end < hi + 0.05:
                distance = abs(finish - end)
                if distance <= 5:
                    candidates.append((distance, mi, owner[stream, turn]))
    used_messages = set()
    used_replies = set()
    assignment = {}
    for distance, mi, index in sorted(candidates):
        if mi in used_messages or index in used_replies:
            continue
        assignment[index] = (messages[mi], distance)
        used_messages.add(mi)
        used_replies.add(index)
    n = len(cache['response_mass'])
    target = np.full((n, 20), np.nan)
    for i, (message, distance) in assignment.items():
        blocks = list(message['blocks'].values())
        tools = [b for b in blocks if b.get('type') == 'tool_use']
        content = bytes_json(blocks)
        tool = sum((bytes_json(b) for b in tools))
        returned = read = 0.0
        wait = []
        names = []
        for b in tools:
            result = results.get(b.get('id'))
            names.append(b.get('name'))
            if result:
                size = bytes_json(result['block'].get('content'))
                returned += size
                if b.get('name') in ('Read', 'Grep', 'Glob'):
                    read += size
                if result['time'] is not None:
                    wait.append(max(result['time'] - max(message['times']), 0))
        loading = any((b.get('name') == 'Skill' and b.get('id') in results and (not results[b['id']]['block'].get('is_error')) for b in tools))
        text = json.dumps(blocks, ensure_ascii=False)
        den = max(len(text), 1)
        target[i] = [content, tool, float(loading), returned, read, len(tools), names.count('Read'), sum((v in ('Write', 'Edit', 'MultiEdit') for v in names)), names.count('Bash'), max(wait, default=0), sum(wait), sum((c.isdigit() for c in text)) / den, sum((c.isspace() for c in text)) / den, sum((c in '{}[],:;()' for c in text)) / den, sum((ord(c) > 127 for c in text)) / den, text.count('\\n') / den, sum((bytes_json(b) for b in blocks if b.get('type') == 'text')) / max(content, 1), sum((bytes_json(b) for b in blocks if b.get('type') == 'thinking')) / max(content, 1), tool / max(content, 1), distance]
    return target
