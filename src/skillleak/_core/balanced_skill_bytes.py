"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
import joblib
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from evaluate_acisp_fine_records import interpolation

def knots(hist, selected):
    distribution = np.asarray(hist[selected].sum(0)).ravel()
    cdf = np.cumsum(distribution)
    cdf /= cdf[-1]
    return np.unique(np.r_[0, np.searchsorted(cdf, np.linspace(0, 1, 130)[1:-1]), 18432]).astype(float)

def features(reply, hist, nodes):
    basis = (hist @ interpolation(hist.shape[1], nodes)).toarray()
    count = np.asarray(hist.sum(1)).ravel()
    return np.c_[reply['response_mass'] / 1000, count / 1000, basis / 1000, reply['response_global'] / 10]

class Precise(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, 2)
        self.residual = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        return self.linear(x) + self.residual(x)

def fit(reply, hist, owners, indices, path, seed=42, steps=1000):
    selected = np.isin(owners, indices) & np.isfinite(reply['teacher'][:, 0])
    nodes = knots(hist, selected)
    raw = features(reply, hist, nodes)
    sc = StandardScaler().fit(raw[selected])
    x = np.clip(sc.transform(raw[selected]), -12, 12).astype(np.float32)
    teacher = reply['teacher'][selected]
    target = np.c_[teacher[:, 0] + teacher[:, 1], teacher[:, 0]] / 1000
    unique, count = np.unique(owners[selected], return_counts=True)
    counts = dict(zip(unique, count))
    w = np.array([1 / counts[o] for o in owners[selected]], float)
    w /= w.sum()
    initial = Ridge(alpha=1.0).fit(x, target, sample_weight=w * len(w))
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = Precise(x.shape[1]).to(device)
    with torch.no_grad():
        net.linear.weight.copy_(torch.tensor(initial.coef_, dtype=torch.float32, device=device))
        net.linear.bias.copy_(torch.tensor(initial.intercept_, dtype=torch.float32, device=device))
    xx = torch.tensor(x, device=device)
    yy = torch.tensor(target, dtype=torch.float32, device=device)
    ww = torch.tensor(w, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.001)
    curve = []
    for step in range(steps):
        ix = torch.multinomial(ww, 256, replacement=True)
        prediction = net(xx[ix])
        loss = F.smooth_l1_loss(prediction, yy[ix], beta=0.05) + 0.01 * F.smooth_l1_loss(torch.log1p(prediction.clamp_min(0) * 1000), torch.log1p(yy[ix] * 1000))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 250 == 0:
            curve.append(dict(step=step + 1, loss=float(loss.detach())))
            print(path.name, 'precise', curve[-1], flush=True)
    artifact = dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, scaler=sc, knots=nodes, width=x.shape[1], curve=curve, supervised=int(selected.sum()), train_indices=np.asarray(indices), no_class_id_input=True, teacher_source='original training-role native reply timestamps')
    joblib.dump(artifact, path)
    return artifact

def predict(artifact, reply, hist):
    x = np.clip(artifact['scaler'].transform(features(reply, hist, artifact['knots'])), -12, 12).astype(np.float32)
    net = Precise(artifact['width'])
    net.load_state_dict(artifact['state'])
    net.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), 512):
            values.append(net(torch.tensor(x[start:start + 512])).numpy() * 1000)
    return np.maximum(np.concatenate(values), 0)

def phase_features(reply, owners, prediction):
    residual = reply['response_growth'] - prediction[:, 0]
    progress = np.zeros(len(owners))
    count = np.zeros(len(owners))
    for o in np.unique(owners):
        ix = np.flatnonzero(owners == o)
        progress[ix] = np.arange(len(ix)) / max(len(ix) - 1, 1)
        count[ix] = len(ix)
    return np.c_[reply['response_global'], np.sign(residual) * np.log1p(abs(residual)), np.sign(reply['response_growth']) * np.log1p(abs(reply['response_growth'])), progress, np.log1p(count)]

def fit_phase(reply, owners, prediction, train, seed=42, steps=700):
    selected = np.isin(owners, train) & np.isfinite(reply['teacher'][:, 2])
    raw = phase_features(reply, owners, prediction)
    scaler = StandardScaler().fit(raw[selected])
    x = np.clip(scaler.transform(raw[selected]), -8, 8).astype(np.float32)
    y = reply['teacher'][selected, 2].astype(np.float32)
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 1)).to(device)
    xx = torch.tensor(x, device=device)
    yy = torch.tensor(y, device=device)
    positive = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    for step in range(steps):
        ix = torch.randint(len(xx), (256,), device=device)
        p = net(xx[ix]).ravel()
        loss = F.binary_cross_entropy_with_logits(p, yy[ix], pos_weight=positive)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        optimizer.step()
    return dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, width=x.shape[1], scaler=scaler)

def phase_predict(artifact, reply, owners, prediction):
    x = np.clip(artifact['scaler'].transform(phase_features(reply, owners, prediction)), -8, 8).astype(np.float32)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 1))
    net.load_state_dict(artifact['state'])
    net.eval()
    with torch.inference_mode():
        return np.concatenate([net(torch.from_numpy(x[i:i + 512])).numpy().ravel() for i in range(0, len(x), 512)])
