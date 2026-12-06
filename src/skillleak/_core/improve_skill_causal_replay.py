"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import t
from sklearn.mixture import GaussianMixture
import balanced_skill_bytes as byte
from improve_skill_generalization_8575 import OUT, FROZEN
from improve_skill_observation_evidence import source_modes

def fit(args, folder):
    manifest, _, reply, owners, hist = joblib.load(_release_paths.resolve('skill-balanced-20261130/aligned-inputs.joblib'))
    exact = np.load(_release_paths.resolve('skill-balanced-20261130/correct-replay-targets.npz'))['teacher']
    parent = joblib.load(FROZEN / 'main/physical-bank.joblib')
    artifact = dict(joblib.load(OUT / 'causal-replay-01/byte-model.joblib') if args.skill_args else parent['byte'])
    labels = np.array([row['label'] for row in manifest['rows']])
    train = np.array([row['split'] == 'train' and row['label'] in manifest['known'] for row in manifest['rows']])
    fork = source_modes(manifest['names'])
    selected = train[owners] & np.isfinite(exact[:, 0]) & (exact[:, 0] >= 0) & ~fork[labels[owners]]
    raw = byte.features(reply, hist, artifact['knots'])
    x = artifact['scaler'].transform(raw).clip(-12, 12).astype(np.float32)
    xx = torch.tensor(x[selected], device='cuda')
    replay_target = exact[:, 0].copy()
    if args.skill_args:
        replay_target += exact[:, 4] + np.where(exact[:, 5] == 1, exact[:, 2], 0)
    target = np.c_[replay_target[selected], reply['teacher'][selected, 0]] / 1000
    yy = torch.tensor(target, dtype=torch.float32, device='cuda')
    counts = np.bincount(owners[selected], minlength=len(train))
    weights = 1 / counts[owners[selected]]
    ww = torch.tensor(weights / weights.sum(), dtype=torch.float32, device='cuda')
    torch.manual_seed(42)
    net = byte.Precise(artifact['width']).cuda()
    net.load_state_dict(artifact['state'])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0002, weight_decay=0.01)
    curve = []
    for step in range(args.steps):
        index = torch.multinomial(ww, 256, replacement=True)
        prediction = net(xx[index])
        loss = F.smooth_l1_loss(prediction[:, 0], yy[index, 0], beta=0.1)
        loss += 0.1 * F.smooth_l1_loss(prediction[:, 1], yy[index, 1], beta=0.1)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 200 == 0:
            point = dict(step=step + 1, loss=float(loss.detach()))
            curve.append(point)
            print('ACTUAL REPLAY', point, flush=True)
    artifact.update(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, steps=args.steps, teacher_source='actual replay plus repeated Skill args and launch return' if args.skill_args else 'observed next upload growth minus actual tool returns and actual injected text, original train only', fitting_ids=[row['id'] for i, row in enumerate(manifest['rows']) if train[i]], supervised_events=int(selected.sum()), curve=curve, no_query_log_inputs=True)
    joblib.dump(artifact, folder / 'byte-model.joblib')
    prediction = byte.predict(artifact, reply, hist)
    residual = reply['response_growth'] - prediction[:, 0]
    allowed = train[owners] & np.isfinite(exact[:, 0]) & ~fork[labels[owners]]
    positive = allowed & (exact[:, 5] == 1)
    negative = allowed & (exact[:, 5] == 0)
    error = residual[positive] - parent['lengths'][labels[owners[positive]]]
    df, loc, scale = t.fit(error)
    bias = float(np.median(error))
    sigma = max(float(np.median(abs(error - bias)) * 1.4826), 20.0)
    null = GaussianMixture(6, reg_covar=0.002, n_init=3, random_state=42).fit(np.arcsinh(residual[negative, None] / 1000))
    model = dict(parent, byte=artifact, calibration=dict(bias=bias, sigma=sigma), student=dict(df=df, loc=loc, scale=scale), null=null, fork=fork)
    joblib.dump(model, folder / 'measurement.joblib')
    print('REPLAY CALIBRATION', bias, sigma, df, loc, scale, flush=True)
    return model
