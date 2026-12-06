"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from diagnose_interaction_context_usage import accounting
from prepare_balanced_context_native import parse

def features(path):
    usage = accounting(path)
    _, messages, _ = parse(path)
    values = []
    for ctx in dict.fromkeys((m['context'] for m in messages)):
        local = [m for m in messages if m['context'] == ctx]
        x = []
        for msg in local:
            u = usage.get((ctx, msg['id']), {})
            total = sum((u.get(f, 0) for f in ['input_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens']))
            output = u.get('output_tokens', 0)
            x.append([np.log1p(total), np.log((output + 1) / (total + 1))])
        x = np.asarray(x, np.float32)
        for part in np.array_split(np.arange(len(local)), min(len(local), 64)):
            values.append((np.mean([min(local[i]['times']) for i in part]), x[part].mean(0)))
    values.sort(key=lambda v: v[0])
    a = np.stack([v for _, v in values])
    if len(a) > 128:
        a = np.stack([v.mean(0) for v in np.array_split(a, 128)])
    out = np.zeros((128, 2), np.float32)
    out[:len(a)] = a
    return out
