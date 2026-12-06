"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import copy, time
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from balanced_skill_model import Branch, geometry_loss, gallery_groups, retrieval
from pooled_skill_model import sampling_weights
from acisp_compatible_loss import cross_prompt_loss
from prepare_staged_collection import save
FIELDS = {'quantity': [0, 15, 19, 35, 36, 37, 38, 39, 40, 41, 42], 'process': list(range(4, 15)) + [17, 18, 27, 28, 29, 30, 31, 32, 33], 'morphology': [1, 2, 3, 20, 21, 22, 23, 24, 25]}
ALL_FIELDS = sorted(set(sum(FIELDS.values(), [])))

class EventPredictor(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, len(ALL_FIELDS)))

    def forward(self, x):
        return self.net(x)

class SharedSequence(nn.Module):

    def __init__(self, classes):
        super().__init__()
        self.branches = nn.ModuleDict({name: Branch({'common': len(fields)}, classes) for name, fields in FIELDS.items()})

def fit_event(data, train, steps=1000):
    torch.manual_seed(42)
    device = 'cuda'
    flow = data['flow_x']
    native = data['native_x'][:, :, ALL_FIELDS]
    fs = StandardScaler().fit(flow[train][data['flow_mask'][train]])
    ns = StandardScaler().fit(native[train][data['native_mask'][train]])
    bi, fi = np.where(data['pairs'][train] >= 0)
    ni = data['pairs'][train][bi, fi]
    ci = train[bi]
    x = np.clip(fs.transform(flow[ci, fi]), -8, 8).astype(np.float32)
    target = np.clip(ns.transform(native[ci, ni]), -8, 8).astype(np.float32)
    xx = torch.tensor(x, device=device)
    tt = torch.tensor(target, device=device)
    predictor = EventPredictor(flow.shape[-1]).to(device)
    opt = torch.optim.AdamW(predictor.parameters(), lr=0.001, weight_decay=0.02)
    groups = {n: [ALL_FIELDS.index(i) for i in fields] for n, fields in FIELDS.items()}
    for step in range(steps):
        ix = torch.randint(len(x), (128,), device=device)
        predictor.train()
        p = predictor(xx[ix])
        loss = sum((F.smooth_l1_loss(p[:, fields], tt[ix][:, fields]) for fields in groups.values())) / len(groups)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(predictor.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    return (dict(state={k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}, flow_scaler=fs, native_scaler=ns, steps=steps, paired_events=len(x), class_id_input=False), predictor.eval())

def representation(event, data, flow_indices):
    predictor = EventPredictor(data['flow_x'].shape[-1])
    predictor.load_state_dict(event['state'])
    predictor.eval()
    x = np.clip((data['flow_x'] - event['flow_scaler'].mean_) / event['flow_scaler'].scale_, -8, 8).astype(np.float32)
    f = np.zeros((len(x), 128, len(ALL_FIELDS)), np.float32)
    with torch.inference_mode():
        for start in range(0, len(flow_indices), 64):
            ix = flow_indices[start:start + 64]
            f[ix] = predictor(torch.tensor(x[ix])).numpy()
    g = np.clip((data['native_x'][:, :, ALL_FIELDS] - event['native_scaler'].mean_) / event['native_scaler'].scale_, -8, 8).astype(np.float32)
    return dict(flow=f, native=g, flow_mask=data['flow_mask'], native_mask=data['native_mask'])

def encode(net, x, indices, kind, device='cuda'):
    net.to(device).eval()
    out = {}
    with torch.inference_mode():
        for name, fields in FIELDS.items():
            mapping = [ALL_FIELDS.index(i) for i in fields]
            vectors = []
            for start in range(0, len(indices), 64):
                ix = indices[start:start + 64]
                z = net.branches[name](torch.tensor(x[kind][ix][:, :, mapping], device=device), torch.tensor(x[kind + '_mask'][ix], device=device), 'common')[0]
                vectors.append(z.cpu().numpy())
            out[name] = np.concatenate(vectors)
    return out

def scores(net, x, rows, gallery, query, train):
    q = encode(net, x, query, 'flow')
    g = encode(net, x, gallery, 'native')
    f = encode(net, x, train, 'flow')
    out = {}
    for name in FIELDS:
        v, c = gallery_groups(g[name], rows, gallery)
        out[name] = retrieval(q[name], v, c)
        v, c = gallery_groups(f[name], rows, train)
        out[name + '_seen'] = retrieval(q[name], v, c)
    return (out, q)

def fit(data, rows, train, query, gallery, known, folder, steps=1600, fixed_step=False):
    from payloadfree_model import combine
    torch.set_num_threads(2)
    device = 'cuda'
    y = np.array([r['label'] for r in rows])
    group = np.array([r['group'] for r in rows])
    event, _ = fit_event(data, train)
    x = representation(event, data, np.unique(np.r_[train, query]))
    from scipy.stats import spearmanr
    if not fixed_step:
        held = np.flatnonzero(np.array([r['split'] == 'train' for r in rows]) & np.isin(y, np.setdiff1d(np.unique(y[query]), known)))
        bi, fi = np.where(data['pairs'][held] >= 0)
        ni = data['pairs'][held][bi, fi]
        ci = held[bi]
        predictor = EventPredictor(data['flow_x'].shape[-1])
        predictor.load_state_dict(event['state'])
        predictor.eval()
        fx = np.clip(event['flow_scaler'].transform(data['flow_x'][ci, fi]), -8, 8).astype(np.float32)
        with torch.inference_mode():
            pred = predictor(torch.tensor(fx)).numpy()
        target = np.clip(event['native_scaler'].transform(data['native_x'][ci, ni][:, ALL_FIELDS]), -8, 8)
        diagnostics = []
        for j, field in enumerate(ALL_FIELDS):
            varies = np.ptp(target[:, j]) > 1e-07 and np.ptp(pred[:, j]) > 1e-07
            rho = float(spearmanr(target[:, j], pred[:, j]).statistic) if varies else None
            diagnostics.append(dict(field=field, spearman=rho if rho is None or np.isfinite(rho) else None, mse=float(np.mean((target[:, j] - pred[:, j]) ** 2)), constant_training_mean_mse=float(np.mean(target[:, j] ** 2))))
        save(folder / 'event-heldclass-diagnosis.json', dict(paired_events=len(ci), allowed_internal_classes=np.unique(y[held]).tolist(), fields=diagnostics, query_logs_read=False, actual_unseen_flow_used=False))
    torch.manual_seed(42)
    net = SharedSequence(len(known)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    xx = {k: torch.tensor(v[train], device=device) for k, v in x.items()}
    target = torch.tensor(np.searchsorted(known, y[train]), device=device)
    label = torch.tensor(y[train], device=device)
    prompts = torch.tensor(np.unique(group[train], return_inverse=True)[1], device=device)
    sampling = torch.tensor(sampling_weights(y[train], group[train]), device=device, dtype=torch.float32)
    candidates = np.unique(y[query])
    best = None
    rankbest = None
    curve = []
    start = time.perf_counter()
    ema = {n: 1.0 for n in FIELDS}
    for step in range(steps):
        net.train()
        ix = torch.multinomial(sampling, 64, replacement=True)
        losses = []
        for name, fields in FIELDS.items():
            mapping = [ALL_FIELDS.index(i) for i in fields]
            branch = net.branches[name]
            q, qc, qr, qt = branch(xx['flow'][ix][:, :, mapping], xx['flow_mask'][ix], 'common')
            g, gc, gr, gt = branch(xx['native'][ix][:, :, mapping], xx['native_mask'][ix], 'common')
            pair = (1 - (q * g).sum(1)).mean()
            sim = q @ g.T / 0.1
            contrast = 0.5 * (cross_prompt_loss(sim, label[ix], prompts[ix]) + cross_prompt_loss(sim.T, label[ix], prompts[ix]))
            ce = 0.5 * (F.cross_entropy(qc, target[ix]) + F.cross_entropy(gc, target[ix]))
            reconstruction = 0.5 * (qr + gr)
            geometry = 0.5 * (geometry_loss(q, qt) + geometry_loss(g, gt))
            loss = 0.5 * (pair + contrast) + 0.2 * ce + 0.3 * (reconstruction + geometry)
            ema[name] = 0.99 * ema[name] + 0.01 * float(loss.detach())
            losses.append(loss / max(ema[name], 0.05))
        loss = sum(losses) / len(losses)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 400 == 0 or step == steps - 1:
            if fixed_step:
                point = dict(step=step + 1, seconds=time.perf_counter() - start, validation_used=False, loss=float(loss.detach()))
                curve.append(point)
                save(folder / 'progress.json', point)
                print('shared fixed-step refit', point, flush=True)
                if step == steps - 1:
                    best = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
                    beststep = step + 1
                continue
            v, _ = scores(net, x, rows, gallery, query, train)
            s = combine(v, candidates, known)
            p = candidates[s.argmax(1)]
            seen = np.isin(y[query], known)
            a = float((p[seen] == y[query][seen]).mean())
            b = float((p[~seen] == y[query][~seen]).mean())
            rank = (min(a / 0.9, b / 0.8), 2 * a * b / max(a + b, 1e-09))
            point = dict(step=step + 1, seen=a, unseen=b, criterion=rank[0], harmonic=rank[1], seconds=time.perf_counter() - start)
            curve.append(point)
            save(folder / 'progress.json', point)
            print('shared execution coordinates', folder.name, point, flush=True)
            if rankbest is None or rank > rankbest:
                best = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
                rankbest = rank
                beststep = step + 1
    artifact = dict(state=best, event=event, known=known, best_step=beststep, curve=curve, train_ids=[rows[i]['id'] for i in train], fields=FIELDS, body_length_table_used=False, query_logs_read=False, new_online_calls=0, fixed_step=fixed_step)
    joblib.dump(artifact, folder / 'model.joblib')
    return artifact

def restore(a, data, flow_indices):
    net = SharedSequence(len(a['known']))
    net.load_state_dict(a['state'])
    return (net, representation(a['event'], data, flow_indices))
