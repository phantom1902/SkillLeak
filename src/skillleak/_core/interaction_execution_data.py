"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from payloadfree_data import bursts
from prepare_acisp_reply_supervision import response_features

def encode(records):
    from payloadfree_data import encode as timing
    clock, mask, windows, parts = timing(records)
    end = records[:, 0].max()
    events = []
    for stream in np.unique(records[:, 3]):
        p = records[records[:, 3] == stream]
        p = p[np.argsort(p[:, 0], kind='stable')]
        if not np.any(p[:, 1] == 0) or not np.any(p[:, 1] == 1):
            continue
        up = p[p[:, 1] == 0]
        down = p[p[:, 1] == 1]
        requests = bursts(up[:, 0])
        previous = None
        previous_count = None
        for j, (a, b) in enumerate(requests):
            stop = requests[j + 1][0] if j + 1 < len(requests) else end + 1e-06
            u = up[(up[:, 0] >= a) & (up[:, 0] <= b)]
            r = down[(down[:, 0] >= b) & (down[:, 0] < stop)]
            if len(r):
                g, _, mass = response_features(r[:, [0, 2]])
            else:
                g = np.zeros(76, np.float32)
                mass = 0.0
            total = u[:, 2].sum()
            count = len(u)
            median = np.median(u[:, 2])
            p10, p90 = np.quantile(u[:, 2], [0.1, 0.9])
            delta = 0.0 if previous is None else total - previous
            relative = 0.0 if previous is None else np.log((total + 1) / (previous + 1))
            extra = [np.log1p(total), np.log1p(count), np.log1p(median), np.log1p(p10), np.log1p(p90), np.sign(delta) * np.log1p(abs(delta)), relative, np.log((mass + 1) / (total + 1)), total / max(total + mass, 1), np.log((len(r) + 1) / (count + 1))]
            events.append((a, np.r_[g, extra]))
            previous = total
            previous_count = count
    events.sort(key=lambda v: v[0])
    assert len(events) == sum((len(p) for p in parts))
    added = np.zeros((128, 86), np.float32)
    for i, part in enumerate(parts):
        added[i] = np.mean([events[j][1] for j in part], axis=0)
    return (np.concatenate((clock, added), axis=1), mask)
