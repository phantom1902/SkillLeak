"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
COEFFICIENTS = np.array([0.6, 0.4, 0.15, 0.2], np.float32)

def validate(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] != 4 or (not len(x)) or (not np.isfinite(x).all()):
        raise ValueError('Expected finite query/candidate/four-evidence scores')
    return x

def query_statistics(x):
    x = validate(x).astype(np.float64)
    centered = x - x.mean(1, keepdims=True)
    sd = np.sqrt(np.mean(centered ** 2, axis=1))
    z = centered / np.maximum(sd[:, None, :], 1e-06)
    ordered = np.sort(z, axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    probabilities = np.exp(z - z.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    entropy = -(probabilities * np.log(np.maximum(probabilities, 1e-20))).sum(1) / np.log(x.shape[1])
    correlation = (z * z[:, :, :1]).mean(1)
    return np.concatenate((np.log1p(sd), gap, entropy, correlation), axis=1).astype(np.float32)

def group_weights(labels, groups):
    labels, groups = (np.asarray(labels), np.asarray(groups))
    if labels.shape != groups.shape or not len(labels):
        raise ValueError('Labels and groups must align')
    weights = np.zeros(len(labels), np.float64)
    classes = np.unique(labels)
    for label in classes:
        selected = np.flatnonzero(labels == label)
        names = np.unique(groups[selected])
        for group in names:
            rows = selected[groups[selected] == group]
            weights[rows] = 1 / (len(classes) * len(names) * len(rows))
    return weights / weights.sum()

def inner_parts(labels, groups):
    result = np.empty(len(labels), np.int64)
    for label in np.unique(labels):
        names = sorted(np.unique(groups[labels == label]), key=lambda s: hashlib.sha256(str(s).encode()).hexdigest())
        for i, group in enumerate(names):
            result[(labels == label) & (groups == group)] = i % 3
    return result

class Reliability(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return 1 + 0.5 * self.net(x).tanh()

def fit_gate(x, labels, groups, known, regularization, steps=400, seed=42):
    x = validate(x)
    labels, groups = (np.asarray(labels), np.asarray(groups))
    if not np.isin(labels, known).all():
        raise ValueError('Actual unseen query labels are forbidden in fusion fitting')
    if len(labels) != len(x) or len(groups) != len(x):
        raise ValueError('Calibration rows do not align')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(query_statistics(x))
    raw = scaler.transform(query_statistics(x)).clip(-8, 8).astype(np.float32)
    xx, rr, yy, ww = (torch.tensor(v) for v in (x, raw, labels.astype(np.int64), group_weights(labels, groups).astype(np.float32)))
    net = Reliability()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    coefficients = torch.tensor(COEFFICIENTS)
    curve = []
    for step in range(steps):
        index = torch.multinomial(ww, 64, replacement=True)
        gains = net(rr[index])
        scores = (xx[index] * gains[:, None, :] * coefficients).sum(2)
        loss = F.cross_entropy(3 * scores, yy[index], label_smoothing=0.02)
        loss += regularization * (gains - 1).square().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 100 == 0:
            curve.append(dict(step=step + 1, loss=float(loss.detach())))
    return dict(kind='shared-bounded-reliability', state={k: v.detach().clone() for k, v in net.state_dict().items()}, scaler=scaler, steps=steps, seed=seed, regularization=float(regularization), curve=curve, fitted_labels=sorted(map(int, np.unique(labels))), candidate_specific_parameters=False, query_log_input=False, gain_bounds=[0.5, 1.5])

def predict_gate(artifact, x):
    x = validate(x)
    if artifact['kind'] == 'identity':
        gains = np.ones((len(x), 4), np.float32)
    else:
        net = Reliability()
        net.load_state_dict(artifact['state'])
        net.eval()
        raw = artifact['scaler'].transform(query_statistics(x)).clip(-8, 8).astype(np.float32)
        with torch.inference_mode():
            gains = net(torch.tensor(raw)).numpy()
    return ((x * gains[:, None, :] * COEFFICIENTS).sum(2), gains)

def macro_accuracy(scores, labels):
    p = scores.argmax(1)
    return float(np.mean([np.mean(p[labels == c] == c) for c in np.unique(labels)]))

def select_gate(x, labels, groups, known):
    """Group-CV on allowed known validation tasks; no outer-test inputs."""
    if not np.isin(labels, known).all():
        raise ValueError('Actual unseen query in gate selection')
    partition = inner_parts(labels, groups)
    trials = []
    candidates = ['identity', 0.1, 1.0]
    for regularization in candidates:
        prediction = np.zeros(x.shape[:2], np.float32)
        for fold in range(3):
            train = np.flatnonzero(partition != fold)
            test = np.flatnonzero(partition == fold)
            if not len(test):
                continue
            artifact = dict(kind='identity') if regularization == 'identity' else fit_gate(x[train], labels[train], groups[train], known, regularization)
            prediction[test] = predict_gate(artifact, x[test])[0]
        trials.append(dict(regularization=regularization, macro_accuracy=macro_accuracy(prediction, labels), correct=int((prediction.argmax(1) == labels).sum()), n=len(labels)))
    best = max(trials, key=lambda r: (r['macro_accuracy'], r['regularization'] == 'identity', r['regularization'] if r['regularization'] != 'identity' else 0))
    a = dict(kind='identity') if best['regularization'] == 'identity' else fit_gate(x, labels, groups, known, best['regularization'])
    return (a, dict(selected=best, trials=trials, fitted_queries='outer validation known classes only', test_used_for_selection=False, actual_unseen_queries_fitted=False))
