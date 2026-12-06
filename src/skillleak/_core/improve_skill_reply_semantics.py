"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
import balanced_skill_bytes as byte
from improve_skill_generalization_8575 import OUT

class ReplySemantic(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.sequence = nn.Sequential(nn.Conv1d(6, 32, 5, padding=2), nn.SiLU(), nn.Conv1d(32, 48, 5, dilation=2, padding=4), nn.SiLU(), nn.Conv1d(48, 48, 3, padding=1), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(width + 96, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15), nn.Linear(96, 64), nn.SiLU())
        self.tool = nn.Linear(64, 5)
        self.attribute = nn.Linear(64, 3)

    def forward(self, x, seq):
        mask = seq[:, :, -1] > 0
        h = self.sequence(seq.transpose(1, 2)).transpose(1, 2)
        mean = (h * mask[:, :, None]).sum(1) / mask.sum(1)[:, None].clamp_min(1)
        peak = h.masked_fill(~mask[:, :, None], -10000.0).amax(1)
        z = self.fuse(torch.cat((x, mean, peak), 1))
        return (self.tool(z), self.attribute(z))

def features(reply, prediction):
    residual = reply['response_growth'] - prediction[:, 0]
    return np.c_[reply['response_global'], np.log1p(prediction), np.sign(residual) * np.log1p(abs(residual)), np.sign(reply['response_growth']) * np.log1p(abs(reply['response_growth']))].astype(np.float32)

def fit(args, folder):
    m, _, r, o, h = joblib.load(_release_paths.resolve('skill-balanced-20261130/aligned-inputs.joblib'))
    causal = joblib.load(OUT / 'causal-replay-01/measurement.joblib')
    prediction = byte.predict(causal['byte'], r, h)
    train = np.array([row['split'] == 'train' and row['label'] in m['known'] for row in m['rows']])
    selected = train[o] & np.isfinite(r['teacher'][:, 2])
    raw = features(r, prediction)
    scaler = StandardScaler().fit(raw[selected])
    x = scaler.transform(raw[selected]).clip(-8, 8).astype(np.float32)
    teacher = r['teacher'][selected]
    target = np.c_[teacher[:, 2] > 0, teacher[:, 6] > 0, teacher[:, 7] > 0, teacher[:, 8] > 0, teacher[:, 5] > 0].astype(np.float32)
    attributes = np.log1p(np.maximum(teacher[:, [0, 1, 5]], 0)) / 10
    pw = np.minimum((len(target) - target.sum(0)) / np.maximum(target.sum(0), 1), 30).astype(np.float32)
    selected_owners = o[selected]
    counts = np.bincount(selected_owners, minlength=len(m['rows']))
    weights = 1 / counts[selected_owners]
    weights /= weights.sum()
    xx, ss, yy, aa, ww, pp = [torch.tensor(a, device='cuda', dtype=torch.float32) for a in (x, r['response_sequence'][selected], target, attributes, weights, pw)]
    torch.manual_seed(42)
    net = ReplySemantic(x.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.03)
    curve = []
    for step in range(args.steps):
        ix = torch.multinomial(ww, 128, replacement=True)
        p, a = net(xx[ix], ss[ix])
        losses = F.binary_cross_entropy_with_logits(p, yy[ix], pos_weight=pp, reduction='none')
        loss = losses[:, 0].mean() + 0.2 * losses[:, 1:].mean() + 0.1 * F.smooth_l1_loss(a, aa[ix])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 400 == 0:
            point = dict(step=step + 1, loss=float(loss.detach()))
            curve.append(point)
            print('REPLY SEMANTICS', point, flush=True)
    artifact = dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, width=x.shape[1], scaler=scaler, seed=42, steps=args.steps, curve=curve, train_ids=[row['id'] for i, row in enumerate(m['rows']) if train[i]], response_sequences_used=True, absolute_round_input=False, class_id_input=False, query_logs_input=False)
    joblib.dump(artifact, folder / 'phase-model.joblib')
    return (artifact, causal)
