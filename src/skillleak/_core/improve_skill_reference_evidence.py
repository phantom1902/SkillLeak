"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import joblib
import numpy as np
import torch
from scipy.special import logsumexp, expit
from scipy.stats import t
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import balanced_skill_bytes as byte
from improve_skill_generalization_8575 import OUT, FROZEN
from improve_skill_measurement_uncertainty import Uncertainty, features
from improve_skill_reply_semantics import ReplySemantic, features as semantic_features

def fit(args, folder):
    m, _, r, o, h = joblib.load(_release_paths.resolve('skill-balanced-20261130/aligned-inputs.joblib'))
    banks = [joblib.load(FROZEN / 'main/physical-bank.joblib'), joblib.load(OUT / 'causal-replay-01/measurement.joblib'), joblib.load(OUT / 'causal-replay-args-01/measurement.joblib')]
    ps = [byte.predict(bank['byte'], r, h) for bank in banks]
    train = np.array([row['split'] == 'train' and row['label'] in m['known'] for row in m['rows']])
    valid = train[o] & np.isfinite(r['teacher'][:, 2])
    positive = valid & (r['teacher'][:, 6] > 0) & (r['teacher'][:, 5] == r['teacher'][:, 6]) & (r['teacher'][:, 3] > 0)
    raw = features(r, ps)
    scaler = StandardScaler().fit(raw[positive])
    x = scaler.transform(raw[positive]).clip(-8, 8).astype(np.float32)
    residual = np.stack([r['response_growth'] - p[:, 0] for p in ps], 1)
    target = r['teacher'][:, 3]
    biases = np.array([np.median(residual[positive, j] - target[positive]) for j in range(3)])
    means = residual - biases
    scales = np.array([max(np.median(abs(means[positive, j] - target[positive])) * 1.4826, 50.0) for j in range(3)])
    counts = np.bincount(o[positive], minlength=len(m['rows']))
    weight = 1 / counts[o[positive]]
    weight /= weight.sum()
    xx, mu, yy, ww, ss = [torch.tensor(v, dtype=torch.float32, device='cuda') for v in (x, means[positive], target[positive], weight, scales)]
    torch.manual_seed(args.seed)
    net = Uncertainty(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.05)
    for step in range(args.steps):
        ix = torch.multinomial(ww, 128, replacement=True)
        logw, multiplier, _ = net(xx[ix])
        sd = multiplier * ss
        lp = -2 * torch.log1p(((mu[ix] - yy[ix, None]) / sd).square() / 3) - sd.log()
        loss = -torch.logsumexp(logw + lp, 1).mean() + 0.01 * (multiplier - 1).square().mean() + 0.02 * logw.exp().square().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 300 == 0:
            print('READ UNCERTAINTY', step + 1, float(loss.detach()), flush=True)
    nulls = [GaussianMixture(8, reg_covar=0.002, n_init=3, random_state=42).fit(np.arcsinh(means[valid, j, None] / 1000)) for j in range(3)]
    artifact = dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, scaler=scaler, scales=scales, biases=biases, nulls=nulls, width=x.shape[-1], steps=args.steps, seed=args.seed, positive_read_events=int(positive.sum()), train_ids=[row['id'] for i, row in enumerate(m['rows']) if train[i]], class_id_input=False, query_logs_input=False)
    joblib.dump(artifact, folder / 'read-uncertainty.joblib')
    print('READ MODEL', int(positive.sum()), 'events', 'scales', scales, flush=True)
    return (artifact, banks)

def read_prior(reply, prediction):
    a = joblib.load(OUT / 'reply-semantics-01/phase-model.joblib')
    x = a['scaler'].transform(semantic_features(reply, prediction)).clip(-8, 8).astype(np.float32)
    net = ReplySemantic(a['width'])
    net.load_state_dict(a['state'])
    net.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), 256):
            p, _ = net(torch.tensor(x[start:start + 256]), torch.tensor(reply['response_sequence'][start:start + 256]))
            values.append(p[:, 1].numpy())
    return expit(np.concatenate(values))

def score(artifact, banks, catalog, inputs, read_weight):
    records = catalog['records']
    lengths = np.array([r['size'] for r in records])
    labels = np.array([r['label'] for r in records])
    frequency = np.array([r['frequency'] for r in records])
    ps = [byte.predict(bank['byte'], inputs['reply'], inputs['hist']) for bank in banks]
    raw = features(inputs['reply'], ps)
    x = artifact['scaler'].transform(raw).clip(-8, 8).astype(np.float32)
    net = Uncertainty(x.shape[-1])
    net.load_state_dict(artifact['state'])
    net.eval()
    with torch.inference_mode():
        logw, multiplier, _ = net(torch.tensor(x))
    logw = logw.numpy()
    sd = multiplier.numpy() * artifact['scales']
    means = np.stack([inputs['reply']['response_growth'] - p[:, 0] - bias for p, bias in zip(ps, artifact['biases'])], 1)
    null = np.stack([model.score_samples(np.arcsinh(means[:, j, None] / 1000)) - 0.5 * np.log1p((means[:, j] / 1000) ** 2) - np.log(1000) for j, model in enumerate(artifact['nulls'])], 1)
    probability = read_prior(inputs['reply'], ps[1])
    result = np.zeros((len(inputs['ids']), 45), np.float64)
    for q in range(len(inputs['ids'])):
        selected = np.flatnonzero(inputs['owners'] == q)
        lp = t.logpdf(means[selected, :, None] - lengths, 3, scale=sd[selected, :, None])
        bf = logsumexp(logw[selected, :, None] + lp, axis=1) - logsumexp(logw[selected] + null[selected], axis=1)[:, None]
        prior = (1 - read_weight) / len(selected) + read_weight * probability[selected] / max(probability[selected].sum(), 1e-12)
        anchor = logsumexp(bf + np.log(prior[:, None]), axis=0)
        for c in range(45):
            valid = labels == c
            if valid.any():
                value = logsumexp(anchor[valid] + np.log(frequency[valid])) - np.log(frequency[valid].sum())
                result[q, c] = np.logaddexp(0, value)
    return result
