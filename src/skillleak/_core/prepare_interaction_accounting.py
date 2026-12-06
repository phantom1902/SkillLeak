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
        total = np.array([sum((usage.get((ctx, m['id']), {}).get(f, 0) for f in ['input_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'])) for m in local], float)
        x = np.zeros((len(local), 4), np.float32)
        for j in range(len(local)):
            present = j + 1 < len(local) and total[j] > 0 and (total[j + 1] > 0)
            change = total[j + 1] - total[j] if present else 0.0
            relative = total[j] - total[0] if total[j] > 0 and total[0] > 0 else 0.0
            x[j] = [np.sign(change) * np.log1p(abs(change)), np.log((total[j + 1] + 1) / (total[j] + 1)) if present else 0.0, np.sign(relative) * np.log1p(abs(relative)), float(j + 1 < len(local))]
        for part in np.array_split(np.arange(len(local)), min(len(local), 64)):
            values.append((np.mean([min(local[i]['times']) for i in part]), x[part].mean(0)))
    values.sort(key=lambda v: v[0])
    a = np.stack([v for _, v in values])
    if len(a) > 128:
        a = np.stack([v.mean(0) for v in np.array_split(a, 128)])
    out = np.zeros((128, 4), np.float32)
    out[:len(a)] = a
    return out
