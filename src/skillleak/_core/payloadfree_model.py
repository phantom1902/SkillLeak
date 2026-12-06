"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from pooled_skill_model import standardized_scores
CHANNELS = {'rhythm': dict(flow=list(range(12)) + [19, 20], native=[11, 12, 15]), 'control': dict(flow=list(range(12)) + [13, 16, 19, 21, 22], native=list(range(13)) + [14, 15]), 'topology': dict(flow=list(range(8, 24)), native=[14, 16, 17, 18, 19, 20])}

def combine(components, candidates, known, weights=None, alpha=0.5, bias=0):
    weights = {n: 1 / 3 for n in CHANNELS} if weights is None else weights
    result = 0
    seen = np.isin(candidates, known)
    for n, w in weights.items():
        s = components[n][:, candidates].copy()
        s[:, seen] = (1 - alpha) * s[:, seen] + alpha * components[n + '_seen'][:, candidates][:, seen]
        result = result + w * standardized_scores(s)
    result[:, seen] -= bias
    return result
