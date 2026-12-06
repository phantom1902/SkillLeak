"""Final SkillLeak method component; historical experiment entry points omitted."""
from __future__ import annotations
import _release_paths
import numpy as np
BINS = np.geomspace(16, 18432, 33)

def response_features(records):
    """Retain response-local magnitude, record composition, and ordered windows."""
    time, sizes = np.asarray(records, float).T
    count, total = (len(sizes), sizes.sum())
    delay = np.maximum(0, np.diff(time, prepend=time[0]))
    log_size = np.log1p(sizes)
    global_ = np.r_[np.log1p(total), np.log1p(count), np.log1p(total / count), np.log1p(time[-1] - time[0]), np.quantile(log_size, [0.1, 0.25, 0.5, 0.75, 0.9]), log_size[0], log_size[-1], np.log1p(delay.max()), np.sqrt(np.histogram(sizes, BINS)[0] / count), np.sqrt(np.histogram(sizes, BINS, weights=sizes)[0] / total)]
    sequence = np.zeros((64, 6), np.float32)
    for j, indices in enumerate(np.array_split(np.arange(count), min(count, 64))):
        sequence[j] = [log_size[indices].mean() / 10, log_size[indices].max() / 10, np.log1p(len(indices)) / 5, sizes[indices].sum() / total, np.log1p(delay[indices].mean()), 1.0]
    return (global_.astype(np.float32), sequence, total)
