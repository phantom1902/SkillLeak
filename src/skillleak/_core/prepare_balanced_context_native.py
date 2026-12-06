"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from collections import OrderedDict
from datetime import datetime
import json
import numpy as np
from balanced_skill_data import POOLED
from prepare_acisp_crossmodal_sequence import sequence

def key(e):
    return (e.get('sessionId'), e.get('agentId') or 'main')

def parse(path):
    contexts = OrderedDict()
    messages = OrderedDict()
    initial = {}
    started = set()
    for line in path.read_text('utf8').splitlines():
        e = json.loads(line)
        ctx = key(e)
        contexts.setdefault(ctx, []).append(e)
        m = e.get('message', {})
        b = m.get('content', []) if isinstance(m, dict) else []
        if isinstance(b, str):
            b = [dict(type='text', text=b)]
        if not isinstance(b, list):
            continue
        if e.get('type') == 'assistant' and m.get('id'):
            started.add(ctx)
            stamp = e.get('timestamp')
            if not stamp:
                raise ValueError('Assistant event lacks timestamp')
            k = (ctx, m['id'])
            message = messages.setdefault(k, dict(context=ctx, id=m['id'], times=[]))
            message['times'].append(datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp())
        elif e.get('type') == 'user' and ctx not in started:
            initial[ctx] = initial.get(ctx, 0) + sum((len(json.dumps(v.get('text', ''), ensure_ascii=False).encode()) for v in b if isinstance(v, dict) and v.get('type') == 'text'))
    return (contexts, list(messages.values()), initial)

def native(row, folder):
    path = POOLED / 'native-inputs' / (row['id'] + '.jsonl')
    contexts, messages, initial = parse(path)
    usable = {m['context'] for m in messages}
    start = min((min(m['times']) for m in messages))
    end = max((max(m['times']) for m in messages))
    order = sorted(usable, key=lambda c: min((min(m['times']) for m in messages if m['context'] == c)))
    values = []
    total = len(messages)
    for number, ctx in enumerate(order):
        dest = folder / f"{row['id']}-{number}.jsonl"
        if not dest.exists():
            dest.write_text(''.join((json.dumps(e, ensure_ascii=False) + '\n' for e in contexts[ctx])), encoding='utf8')
        x, mask = sequence(dest)
        part = x[mask]
        local = [m for m in messages if m['context'] == ctx]
        chunks = np.array_split(np.arange(len(local)), len(part))
        for j, (features, chunk) in enumerate(zip(part, chunks)):
            stamp = np.mean([min(local[i]['times']) for i in chunk])
            fraction = j / max(len(part) - 1, 1)
            values.append((stamp, np.r_[features, (stamp - start) / max(end - start, 1e-06), len(part) / max(total, 1), np.log1p(len(order)), fraction, float(j == 0), np.log1p(initial.get(ctx, 0)) if j == 0 else 0.0]))
    values.sort(key=lambda p: p[0])
    a = np.stack([v for _, v in values])
    if len(a) > 128:
        a = np.stack([v.mean(0) for v in np.array_split(a, 128)])
    x = np.zeros((128, 35), np.float32)
    mask = np.zeros(128, bool)
    x[:len(a)] = a
    mask[:len(a)] = True
    messages.sort(key=lambda m: min(m['times']))
    old_keys = {(m['context'][0], m['id']) for m in messages}
    return (x, mask, messages, dict(contexts=len(order), initial_payloads=[initial.get(c, 0) for c in order], message_key_collisions=len(messages) - len(old_keys), compressed=any((sum((m['context'] == c for m in messages)) > 64 for c in order)) or total > 128))
