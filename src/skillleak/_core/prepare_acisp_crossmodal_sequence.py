"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from pathlib import Path
from collections import OrderedDict
from datetime import datetime
import json, string
import numpy as np
import prepare_acisp_direct_sequence as flow
TOOLS = ['Read', 'Write', 'Edit', 'MultiEdit', 'Bash', 'Skill', 'Grep', 'Glob', 'WebFetch', 'WebSearch']
WIDTH = 29

def sequence(path):
    messages = OrderedDict()
    results = {}
    last = None
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        e = json.loads(line)
        m = e.get('message', {})
        blocks = m.get('content')
        stamp = e.get('timestamp')
        t = datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp() if stamp else None
        if not isinstance(blocks, list):
            continue
        if e.get('type') == 'assistant' and m.get('id'):
            last = m['id']
            a = messages.setdefault(last, dict(blocks={}, tokens=0, times=[], extra=0.0))
            for b in blocks:
                a['blocks'][json.dumps(b, sort_keys=True, ensure_ascii=False)] = b
            a['tokens'] = max(a['tokens'], (m.get('usage') or {}).get('output_tokens', 0) or 0)
            if t is not None:
                a['times'].append(t)
        elif e.get('type') == 'user':
            for b in blocks:
                if b.get('type') == 'tool_result':
                    results[b.get('tool_use_id')] = (flow.prep.json_bytes(b.get('content')), t)
                elif last is not None and b.get('type') == 'text':
                    messages[last]['extra'] += flow.prep.json_bytes(b.get('text', ''))
    rows = []
    for a in messages.values():
        blocks = list(a['blocks'].values())
        r = flow.prep.json_bytes(blocks)
        types = np.array([sum((flow.prep.json_bytes(b) for b in blocks if b.get('type') == t)) for t in ('text', 'thinking', 'tool_use')])
        tools = [b for b in blocks if b.get('type') == 'tool_use']
        count = np.array([sum((b.get('name') == t for b in tools)) for t in TOOLS])
        ret = 0.0
        wait = []
        for b in tools:
            if b.get('id') in results:
                value, stamp = results[b['id']]
                ret += value
                if stamp is not None and a['times']:
                    wait.append(max(stamp - max(a['times']), 0))
        text = '\n'.join((json.dumps(b.get('input', b.get('text', '')), ensure_ascii=False) for b in blocks))
        size = max(len(text), 1)
        chars = np.array([sum((c.isdigit() for c in text)), sum((c.isspace() for c in text)), sum((c in string.punctuation for c in text)), sum((ord(c) > 127 for c in text)), text.count('\n')]) / size
        vals = np.r_[np.log1p(r), types / max(r, 1), np.log1p(count), np.log1p(len(tools)), np.log1p(ret), np.log1p(a['extra']), np.log1p(max(wait, default=0)), np.log1p(sum(wait)), np.log1p(a['tokens']), a['tokens'] / max(r, 1), chars, float(bool(a['tokens'])), float(bool(ret)), np.log1p(max(a['times']) - min(a['times'])) if a['times'] else 0]
        assert len(vals) == WIDTH, (len(vals), WIDTH)
        rows.append(vals)
    if not rows:
        raise ValueError('No assistant events')
    rows = np.stack(rows)
    if len(rows) > 64:
        rows = np.stack([v.mean(0) for v in np.array_split(rows, 64)])
    x = np.zeros((64, WIDTH), np.float32)
    mask = np.zeros(64, bool)
    x[:len(rows)] = rows
    mask[:len(rows)] = True
    assert np.isfinite(x).all()
    return (x, mask)
