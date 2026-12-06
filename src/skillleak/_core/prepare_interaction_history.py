"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import json
import numpy as np
from payloadfree_data import POOLED, bursts
from prepare_balanced_context_native import parse
from prepare_correct_replay_targets import sessions

def size(v):
    return len(json.dumps(v, ensure_ascii=False).encode('utf8'))

def flow_history(records):
    rows = []
    end = records[:, 0].max()
    for stream in np.unique(records[:, 3]):
        p = records[records[:, 3] == stream]
        p = p[np.argsort(p[:, 0], kind='stable')]
        if not np.any(p[:, 1] == 0) or not np.any(p[:, 1] == 1):
            continue
        up = p[p[:, 1] == 0]
        down = p[p[:, 1] == 1]
        events = bursts(up[:, 0])
        amount = np.array([up[(up[:, 0] >= a) & (up[:, 0] <= b), 2].sum() for a, b in events])
        for j, (a, b) in enumerate(events):
            growth = amount[j + 1] - amount[j] if j + 1 < len(events) else 0.0
            startgrowth = amount[j] - amount[0]
            v = [np.sign(growth) * np.log1p(abs(growth)), np.log((amount[j + 1] + 1) / (amount[j] + 1)) if j + 1 < len(events) else 0.0, float(j + 1 < len(events)), np.sign(startgrowth) * np.log1p(abs(startgrowth)), np.log1p(down[down[:, 0] < a, 2].sum())]
            rows.append((a, v))
    rows.sort(key=lambda v: v[0])
    out = np.zeros((128, 5), np.float32)
    for i, part in enumerate(np.array_split(np.arange(len(rows)), min(len(rows), 128))):
        out[i] = np.mean([rows[j][1] for j in part], axis=0)
    return out

def native_history(row):
    path = POOLED / 'native-inputs' / (row['id'] + '.jsonl')
    _, messages, _ = parse(path)
    parsed = sessions(path)
    values = []
    for ctx in dict.fromkeys((v['context'] for v in messages)):
        local = [v for v in messages if v['context'] == ctx]
        prior = np.zeros(4)
        snapshots = []
        for msg in local:
            snapshots.append(np.log1p(prior.copy()))
            blocks = list(parsed[ctx]['messages'][msg['id']].values())
            tools = [b for b in blocks if b.get('type') == 'tool_use']
            returned = [parsed[ctx]['results'][b['id']] for b in tools if b.get('id') in parsed[ctx]['results']]
            prior += np.array([size(blocks), sum((size(b.get('content')) for b in returned)), len(tools), 1.0])
        for part in np.array_split(np.arange(len(local)), min(len(local), 64)):
            values.append((np.mean([min(local[i]['times']) for i in part]), np.mean([snapshots[i] for i in part], axis=0)))
    values.sort(key=lambda v: v[0])
    x = np.stack([v for _, v in values])
    if len(x) > 128:
        x = np.stack([v.mean(0) for v in np.array_split(x, 128)])
    out = np.zeros((128, 4), np.float32)
    out[:len(x)] = x
    return out
