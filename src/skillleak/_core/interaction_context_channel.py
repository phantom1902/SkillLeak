"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import time
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from balanced_skill_model import Branch, gallery_groups, retrieval
from acisp_compatible_loss import cross_prompt_loss
from pooled_skill_model import sampling_weights, standardized_scores
from prepare_staged_collection import save
FIELDS = [39, 40, 41, 42, 43, 44]

class Predictor(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 6))

    def forward(self, x):
        return self.net(x)

def prepare(data, rows, train):
    torch.manual_seed(42)
    fs = StandardScaler().fit(data['flow_x'][train][data['flow_mask'][train]])
    ns = StandardScaler().fit(data['native_x'][train][:, :, FIELDS][data['native_mask'][train]])
    bi, fi = np.where(data['pairs'][train] >= 0)
    ni = data['pairs'][train][bi, fi]
    ci = train[bi]
    xx = torch.tensor(np.clip(fs.transform(data['flow_x'][ci, fi]), -8, 8), device='cuda', dtype=torch.float32)
    tt = torch.tensor(np.clip(ns.transform(data['native_x'][ci, ni][:, FIELDS]), -8, 8), device='cuda', dtype=torch.float32)
    weights = sampling_weights(np.array([rows[i]['label'] for i in train]), np.array([rows[i]['group'] for i in train]))
    count = np.bincount(bi, minlength=len(train))
    w = weights[bi] / count[bi]
    w /= w.sum()
    w = torch.tensor(w, device='cuda', dtype=torch.float32)
    net = Predictor(data['flow_x'].shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    for step in range(1000):
        ix = torch.multinomial(w, 128, replacement=True)
        loss = F.smooth_l1_loss(net(xx[ix]), tt[ix])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    return dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, flow_scaler=fs, native_scaler=ns)

def representation(artifact, data, indices):
    fs = artifact['flow_scaler']
    ns = artifact['native_scaler']
    net = Predictor(data['flow_x'].shape[-1])
    net.load_state_dict(artifact['state'])
    net.eval()
    flow = np.zeros((len(data['flow_x']), 128, 6), np.float32)
    with torch.inference_mode():
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            x = np.clip((data['flow_x'][ix] - fs.mean_) / fs.scale_, -8, 8).astype(np.float32)
            flow[ix] = net(torch.tensor(x)).numpy()
    native = np.clip((data['native_x'][:, :, FIELDS] - ns.mean_) / ns.scale_, -8, 8).astype(np.float32)
    return dict(flow=flow, native=native, flow_mask=data['flow_mask'], native_mask=data['native_mask'])

def encode(net, x, indices, kind):
    net.cuda().eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            values.append(net(torch.tensor(x[kind][ix], device='cuda'), torch.tensor(x[kind + '_mask'][ix], device='cuda'), 'common')[0].cpu().numpy())
    return np.concatenate(values)

def scores(a, data, rows, train, query, gallery):
    net = Branch({'common': 6}, len(a['known']))
    net.load_state_dict(a['state'])
    x = representation(a['event'], data, np.unique(np.r_[train, query]))
    q = encode(net, x, query, 'flow')
    g = encode(net, x, gallery, 'native')
    f = encode(net, x, train, 'flow')
    bank, owner = gallery_groups(g, rows, gallery)
    s = retrieval(q, bank, owner)
    bank, owner = gallery_groups(f, rows, train)
    support = retrieval(q, bank, owner)
    return (dict(context=s, context_seen=support), q)

def fit(data, rows, train, query, gallery, known, folder, steps=1200, fixed_step=False):
    from run_balanced_skill_alignment import metrics
    torch.manual_seed(42)
    event = prepare(data, rows, train)
    x = representation(event, data, np.unique(np.r_[train, query]))
    net = Branch({'common': 6}, len(known)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    xx = {k: torch.tensor(v[train], device='cuda') for k, v in x.items()}
    y = np.array([r['label'] for r in rows])
    group = np.array([r['group'] for r in rows])
    labels = torch.tensor(y[train], device='cuda')
    prompt = torch.tensor(np.unique(group[train], return_inverse=True)[1], device='cuda')
    target = torch.tensor(np.searchsorted(known, y[train]), device='cuda')
    sampler = torch.tensor(sampling_weights(y[train], group[train]), device='cuda', dtype=torch.float32)
    candidates = np.unique(y[query])
    curve = []
    best = None
    rankbest = None
    start = time.perf_counter()
    for step in range(steps):
        net.train()
        ix = torch.multinomial(sampler, 64, replacement=True)
        q, qc, qr, _ = net(xx['flow'][ix], xx['flow_mask'][ix], 'common')
        g, gc, gr, _ = net(xx['native'][ix], xx['native_mask'][ix], 'common')
        sim = q @ g.T / 0.1
        contrast = 0.5 * (cross_prompt_loss(sim, labels[ix], prompt[ix]) + cross_prompt_loss(sim.T, labels[ix], prompt[ix]))
        loss = 0.5 * ((1 - (q * g).sum(1)).mean() + contrast) + 0.1 * (F.cross_entropy(qc, target[ix]) + F.cross_entropy(gc, target[ix])) + 0.15 * (qr + gr)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 300 == 0 or step == steps - 1:
            if fixed_step:
                point = dict(step=step + 1, seconds=time.perf_counter() - start, loss=float(loss.detach()), validation_used=False)
                curve.append(point)
                save(folder / 'progress.json', point)
                print('fixed context-channel refit', folder.name, point, flush=True)
                if step == steps - 1:
                    best = dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, event=event, known=known)
                    beststep = step + 1
                continue
            a = dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, event=event, known=known)
            v, _ = scores(a, data, rows, train, query, gallery)
            s = v['context'][:, candidates].copy()
            supported = np.isin(candidates, known)
            s[:, supported] = v['context_seen'][:, candidates][:, supported]
            s = standardized_scores(s)
            s[:, supported] -= 0.5
            value = metrics(s, y[query], known, candidates)
            rank = (min(value['seen']['accuracy'] / 0.9, value['unseen']['accuracy'] / 0.8), value['harmonic'])
            point = dict(step=step + 1, seen=value['seen']['accuracy'], unseen=value['unseen']['accuracy'], criterion=rank[0], harmonic=rank[1], seconds=time.perf_counter() - start)
            curve.append(point)
            save(folder / 'progress.json', point)
            print('whole execution context channel', folder.name, point, flush=True)
            if rankbest is None or rank > rankbest:
                best = a
                rankbest = rank
                beststep = step + 1
    result = dict(best, curve=curve, best_step=beststep, train_ids=[rows[i]['id'] for i in train], fixed_step=fixed_step)
    joblib.dump(result, folder / 'model.joblib')
    return result
