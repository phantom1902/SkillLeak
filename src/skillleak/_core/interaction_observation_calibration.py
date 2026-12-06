"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import copy, time
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import interaction_shared_attributes as common
from payloadfree_model import combine
from acisp_compatible_loss import cross_prompt_loss
from balanced_skill_model import geometry_loss
from pooled_skill_model import sampling_weights
from prepare_staged_collection import save

class Observation(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, width))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        return x + self.residual(x)

def transform(observation, x):
    if observation is None:
        return x
    net = Observation(len(common.ALL_FIELDS))
    net.load_state_dict(observation)
    net.eval()
    native = x['native'].copy()
    with torch.inference_mode():
        for start in range(0, len(native), 64):
            native[start:start + 64] = net(torch.tensor(native[start:start + 64])).numpy()
    return dict(x, native=native)

def fit_observation(x, data, train):
    torch.manual_seed(42)
    bi, fi = np.where(data['pairs'][train] >= 0)
    ni = data['pairs'][train][bi, fi]
    ci = train[bi]
    xx = torch.tensor(x['native'][ci, ni], device='cuda')
    target = torch.tensor(x['flow'][ci, fi], device='cuda')
    net = Observation(len(common.ALL_FIELDS)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    groups = {n: [common.ALL_FIELDS.index(i) for i in fields] for n, fields in common.FIELDS.items()}
    for step in range(600):
        ix = torch.randint(len(xx), (128,), device='cuda')
        pred = net(xx[ix])
        loss = sum((F.smooth_l1_loss(pred[:, fields], target[ix][:, fields]) + 0.1 * ((pred[:, fields] - xx[ix][:, fields]) ** 2).mean() for fields in groups.values())) / len(groups)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

def evaluate(net, x, rows, train, query, gallery, known, scoring=None):
    values, _ = common.scores(net, x, rows, gallery, query, train)
    candidates = np.unique([rows[i]['label'] for i in query])
    s = combine(values, candidates, known, **{} if scoring is None else scoring)
    y = np.array([rows[i]['label'] for i in query])
    p = candidates[s.argmax(1)]
    seen = np.isin(y, known)
    a = float((p[seen] == y[seen]).mean())
    b = float((p[~seen] == y[~seen]).mean())
    return ((min(a / 0.9, b / 0.8), 2 * a * b / max(a + b, 1e-09)), dict(seen=a, unseen=b))

def fit(initial, data, rows, train, query, gallery, folder, steps=800, fixed_step=False):
    known = initial['known']
    assert set(initial['train_ids']) == {rows[i]['id'] for i in train}
    old, x = common.restore(initial, data, np.unique(np.r_[train, query]))
    observation = fit_observation(x, data, train)
    corrected = transform(observation, x)
    net = common.SharedSequence(len(known)).cuda()
    net.load_state_dict(initial['state'])
    old.cuda().eval()
    best = copy.deepcopy(initial['state'])
    beststep = 0
    bestobs = None
    curve = []
    if not fixed_step:
        rankbest, values = evaluate(old, x, rows, train, query, gallery, known)
        curve = [dict(step=0, criterion=rankbest[0], harmonic=rankbest[1], **values)]
    y = np.array([r['label'] for r in rows])
    group = np.array([r['group'] for r in rows])
    device = 'cuda'
    xx = {k: torch.tensor(v[train], device=device) for k, v in corrected.items()}
    original = {k: torch.tensor(v[train], device=device) for k, v in x.items()}
    target = torch.tensor(np.searchsorted(known, y[train]), device=device)
    label = torch.tensor(y[train], device=device)
    prompts = torch.tensor(np.unique(group[train], return_inverse=True)[1], device=device)
    sampler = torch.tensor(sampling_weights(y[train], group[train]), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.02)
    ema = {n: 1.0 for n in common.FIELDS}
    start = time.perf_counter()
    torch.manual_seed(42)
    for step in range(steps):
        net.train()
        ix = torch.multinomial(sampler, 64, replacement=True)
        losses = []
        for name, fields in common.FIELDS.items():
            mapping = [common.ALL_FIELDS.index(i) for i in fields]
            branch = net.branches[name]
            q, qc, qr, qt = branch(xx['flow'][ix][:, :, mapping], xx['flow_mask'][ix], 'common')
            g, gc, gr, gt = branch(xx['native'][ix][:, :, mapping], xx['native_mask'][ix], 'common')
            with torch.no_grad():
                oq = old.branches[name](original['flow'][ix][:, :, mapping], original['flow_mask'][ix], 'common')[0]
                og = old.branches[name](original['native'][ix][:, :, mapping], original['native_mask'][ix], 'common')[0]
            sim = q @ g.T / 0.1
            contrast = 0.5 * (cross_prompt_loss(sim, label[ix], prompts[ix]) + cross_prompt_loss(sim.T, label[ix], prompts[ix]))
            loss = 0.5 * ((1 - (q * g).sum(1)).mean() + contrast) + 0.1 * (F.cross_entropy(qc, target[ix]) + F.cross_entropy(gc, target[ix]))
            loss += 0.15 * (qr + gr + geometry_loss(q, qt) + geometry_loss(g, gt)) + 0.1 * ((1 - (q * oq).sum(1)).mean() + (1 - (g * og).sum(1)).mean())
            ema[name] = 0.99 * ema[name] + 0.01 * float(loss.detach())
            losses.append(loss / max(ema[name], 0.05))
        loss = sum(losses) / len(losses)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 200 == 0 or step == steps - 1:
            if fixed_step:
                point = dict(step=step + 1, seconds=time.perf_counter() - start, validation_used=False, loss=float(loss.detach()))
                curve.append(point)
                save(folder / 'progress.json', point)
                print('fixed observation refit', point, flush=True)
                if step == steps - 1:
                    best = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
                    bestobs = observation
                    beststep = step + 1
                continue
            rank, values = evaluate(net, corrected, rows, train, query, gallery, known)
            point = dict(step=step + 1, criterion=rank[0], harmonic=rank[1], seconds=time.perf_counter() - start, **values)
            curve.append(point)
            save(folder / 'progress.json', point)
            print('observable-log calibration', folder.name, point, flush=True)
            if rank > rankbest:
                best = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
                beststep = step + 1
                bestobs = observation
                rankbest = rank
    artifact = dict(initial, state=best, observation=bestobs, observation_curve=curve, calibration_best_step=beststep, calibration_fixed_step=fixed_step)
    joblib.dump(artifact, folder / 'model.joblib')
    return artifact

def restore(a, data, flow_indices):
    net, x = common.restore(a, data, flow_indices)
    return (net, transform(a.get('observation'), x))
