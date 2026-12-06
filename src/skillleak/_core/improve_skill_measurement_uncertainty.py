"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import balanced_skill_bytes as byte
from improve_skill_generalization_8575 import OUT, FROZEN
from improve_skill_observation_evidence import source_modes

class Uncertainty(nn.Module):

    def __init__(self, width, offset_bound=0.0):
        super().__init__()
        self.offset_bound = offset_bound
        self.net = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 9 if offset_bound else 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        output = self.net(x)
        scale = 0.5 + 2.5 * output[:, 3:6].sigmoid()
        offset = self.offset_bound * output[:, 6:].tanh() if self.offset_bound else torch.zeros_like(scale)
        return (output[:, :3].log_softmax(1), scale, offset)

def features(reply, predictions):
    p = np.stack([prediction[:, 0] for prediction in predictions], 1)
    difference = p - p.mean(1, keepdims=True)
    return np.c_[reply['response_global'], np.log1p(p), np.sign(difference) * np.log1p(abs(difference))].astype(np.float32)

def fit(args, folder):
    m, _, r, o, h = joblib.load(_release_paths.resolve('skill-balanced-20261130/aligned-inputs.joblib'))
    banks = [joblib.load(FROZEN / 'main/physical-bank.joblib'), joblib.load(OUT / 'causal-replay-01/measurement.joblib'), joblib.load(OUT / 'causal-replay-args-01/measurement.joblib')]
    ps = [byte.predict(bank['byte'], r, h) for bank in banks]
    labels = np.array([row['label'] for row in m['rows']])
    train = np.array([row['split'] == 'train' and row['label'] in m['known'] for row in m['rows']])
    fork = source_modes(m['names'])
    allowed = train[o] & np.isfinite(r['teacher'][:, 2]) & ~fork[labels[o]]
    positive = allowed & (r['teacher'][:, 2] == 1)
    negative = allowed & (r['teacher'][:, 2] == 0)
    means = np.stack([r['response_growth'] - p[:, 0] - bank['calibration']['bias'] for bank, p in zip(banks, ps)], 1)
    target = banks[0]['lengths'][labels[o]]
    scales = np.array([max(np.median(abs(means[positive, j] - target[positive])) * 1.4826, 50.0) for j in range(3)])
    raw = features(r, ps)
    scaler = StandardScaler().fit(raw[positive])
    x = scaler.transform(raw[positive]).clip(-8, 8).astype(np.float32)
    counts = np.bincount(o[positive], minlength=len(m['rows']))
    weights = 1 / counts[o[positive]]
    weights /= weights.sum()
    xx, mu, yy, ww, ss = [torch.tensor(a, device='cuda', dtype=torch.float32) for a in (x, means[positive], target[positive], weights, scales)]
    torch.manual_seed(args.seed)
    net = Uncertainty(x.shape[1], args.offset_bound).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.05)
    for step in range(args.steps):
        ix = torch.multinomial(ww, 128, replacement=True)
        logw, multiplier, offset = net(xx[ix])
        sd = multiplier * ss
        lp = -2 * torch.log1p(((mu[ix] - offset - yy[ix, None]) / sd).square() / 3) - sd.log()
        loss = -torch.logsumexp(logw + lp, 1).mean() + 0.02 * logw.exp().square().sum(1).mean() + 0.01 * (multiplier - 1).square().mean()
        loss += 0.03 * (offset / 128).square().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 300 == 0:
            print('MEASUREMENT UNCERTAINTY', step + 1, float(loss.detach()), flush=True)
    artifact = dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, scaler=scaler, scales=scales, biases=np.array([bank['calibration']['bias'] for bank in banks]), lengths=banks[0]['lengths'], fork=fork, train_ids=[row['id'] for i, row in enumerate(m['rows']) if train[i]], steps=args.steps, seed=args.seed, offset_bound=args.offset_bound, gate_candidate_lengths_input=False, gate_body_estimate_input=False, class_id_input=False, query_logs_input=False)
    old_null = OUT / 'measurement-uncertainty-01/uncertainty.joblib'
    nulls = joblib.load(old_null)['nulls'] if old_null.exists() else [GaussianMixture(6, reg_covar=0.002, n_init=3, random_state=42).fit(np.arcsinh(means[negative, j, None] / 1000)) for j in range(3)]
    artifact['nulls'] = nulls
    joblib.dump(artifact, folder / 'uncertainty.joblib')
    return (artifact, banks)
