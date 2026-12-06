"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from sklearn.metrics import f1_score

def metrics(score, y, known, candidates):
    prediction = np.asarray(candidates)[score.argmax(1)]
    seen = np.isin(y, known)
    out = {}
    for name, mask in [('all', np.ones(len(y), bool)), ('seen', seen), ('unseen', ~seen)]:
        if not mask.any():
            continue
        out[name] = dict(n=int(mask.sum()), correct=int((prediction[mask] == y[mask]).sum()), accuracy=float((prediction[mask] == y[mask]).mean()), macro_f1=float(f1_score(y[mask], prediction[mask], labels=np.unique(y[mask]), average='macro', zero_division=0)))
    if 'seen' in out and 'unseen' in out:
        a, b = (out['seen']['accuracy'], out['unseen']['accuracy'])
        out['harmonic'] = 2 * a * b / max(a + b, 1e-09)
    return out
