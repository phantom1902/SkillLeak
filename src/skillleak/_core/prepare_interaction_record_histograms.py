"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from payloadfree_data import bursts, encode
WIDTH = 640

def bins(lengths):
    lengths = np.asarray(lengths, int)
    assert ((lengths >= 0) & (lengths <= 18432)).all()
    return np.where(lengths <= 255, lengths, 256 + np.minimum(63, (np.log2(np.maximum(lengths, 256) / 256) * 64 / np.log2(18433 / 256)).astype(int)))

def features(records):
    _, mask, windows, parts = encode(records)
    last = records[:, 0].max()
    events = []
    for stream in np.unique(records[:, 3]):
        r = records[records[:, 3] == stream]
        r = r[np.argsort(r[:, 0], kind='stable')]
        up = r[r[:, 1] == 0]
        down = r[r[:, 1] == 1]
        if not len(up) or not len(down):
            continue
        starts = bursts(up[:, 0])
        for j, (a, b) in enumerate(starts):
            end = starts[j + 1][0] if j + 1 < len(starts) else last + 1e-06
            u = up[(up[:, 0] >= a) & (up[:, 0] <= b)]
            d = down[(down[:, 0] >= b) & (down[:, 0] < end)]
            value = np.zeros(WIDTH, np.float32)
            for direction, rr in enumerate([u, d]):
                h = np.bincount(bins(rr[:, 2]), minlength=320).astype(np.float32)
                value[direction * 320:(direction + 1) * 320] = h / max(len(rr), 1)
            events.append((a, value))
    events.sort(key=lambda e: e[0])
    assert len(events) == len(windows)
    x = np.zeros((128, WIDTH), np.float32)
    for j, part in enumerate(parts):
        x[j] = np.mean([events[i][1] for i in part], axis=0)
    return (x, mask)
