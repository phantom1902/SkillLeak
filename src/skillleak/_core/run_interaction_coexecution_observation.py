"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import time
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from interaction_contextual_residual import ContextResidual
from run_interaction_crosschannel import Coexecution, NAMES
from pooled_skill_model import sampling_weights
from acisp_compatible_loss import cross_prompt_loss
from prepare_staged_collection import save

def joined(view, indices, kind, device='cuda'):
    return torch.tensor(np.concatenate([view[n][kind][indices] for n in NAMES], axis=2), device=device)

def teacher_model(a, widths):
    net = Coexecution(widths, len(a['known']), False).cuda()
    net.load_state_dict(a['state'])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net

def fit(views, teacher, data, rows, train, known, folder, event_extra=None):
    torch.manual_seed(42)
    widths = {n: views[0][n]['flow'].shape[-1] for n in NAMES}
    ends = np.cumsum([0] + [widths[n] for n in NAMES])
    net = teacher_model(teacher, widths)
    scaler = StandardScaler().fit(data['flow_x'][train][data['flow_mask'][train]])
    raw = torch.tensor(np.clip((data['flow_x'][train] - scaler.mean_) / scaler.scale_, -8, 8), device='cuda', dtype=torch.float32)
    if event_extra is not None:
        raw = torch.cat([raw, torch.tensor(event_extra[train], device='cuda', dtype=torch.float32)], 2)
    fm = torch.tensor(data['flow_mask'][train], device='cuda')
    nm = torch.tensor(data['native_mask'][train], device='cuda')
    xx = [{kind: joined(v, train, kind) for kind in ['flow', 'native']} for v in views]

    def split(x):
        return {n: x[:, :, ends[j]:ends[j + 1]] for j, n in enumerate(NAMES)}
    old = []
    native = []
    with torch.inference_mode():
        for x in xx:
            old.append(net(split(x['flow']), fm)[0].detach().clone())
            native.append(net(split(x['native']), nm)[0].detach().clone())
    old = [v.clone() for v in old]
    native = [v.clone() for v in native]
    residual = ContextResidual(raw.shape[-1] + ends[-1], int(ends[-1])).cuda()
    opt = torch.optim.AdamW(residual.parameters(), lr=0.0005, weight_decay=0.02)
    y = np.array([r['label'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    labels = torch.tensor(y[train], device='cuda')
    prompts = torch.tensor(np.unique(groups[train], return_inverse=True)[1], device='cuda')
    target = torch.tensor(np.searchsorted(known, y[train]), device='cuda')
    weight = torch.tensor(sampling_weights(y[train], groups[train]), device='cuda', dtype=torch.float32)
    pairs = torch.tensor(data['pairs'][train], device='cuda')
    curve = []
    start = time.perf_counter()
    for step in range(1200):
        residual.train()
        view = step % 3
        ix = torch.multinomial(weight, 48, replacement=True)
        base = xx[view]['flow'][ix]
        delta = 0.5 * torch.tanh(residual(torch.cat([raw[ix], base], 2), fm[ix]))
        corrected = base + delta
        q, qc, _ = net(split(corrected), fm[ix])
        g = native[view][ix]
        sim = q @ g.T / 0.1
        contrast = 0.5 * (cross_prompt_loss(sim, labels[ix], prompts[ix]) + cross_prompt_loss(sim.T, labels[ix], prompts[ix]))
        bi, fi = torch.where(pairs[ix] >= 0)
        ni = pairs[ix][bi, fi]
        local = q.sum() * 0
        if len(bi):
            local = sum((F.smooth_l1_loss(corrected[bi, fi, ends[j]:ends[j + 1]], xx[view]['native'][ix][bi, ni, ends[j]:ends[j + 1]]) for j in range(4))) / 4
        preserve = (1 - (q * old[view][ix]).sum(1)).mean()
        loss = 0.25 * ((1 - (q * g).sum(1)).mean() + contrast) + 0.1 * F.cross_entropy(qc, target[ix])
        loss += 0.25 * local + 0.25 * preserve + 0.02 * (delta[fm[ix]] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(residual.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 400 == 0:
            point = dict(step=step + 1, loss=float(loss.detach()), seconds=time.perf_counter() - start, query_used=False, cuda_allocated=int(torch.cuda.memory_allocated()))
            curve.append(point)
            save(folder / 'progress.json', point)
            print('COEXECUTION OBSERVATION', folder.name, point, flush=True)
    a = dict(state={k: v.detach().cpu().clone() for k, v in residual.state_dict().items()}, scaler=scaler, widths=widths, known=known, steps=1200, curve=curve, train_ids=[rows[i]['id'] for i in train], query_logs_read=False, new_online_calls=0, extra_width=0 if event_extra is None else event_extra.shape[-1])
    joblib.dump(a, folder / 'model.joblib')
    return a

def corrected_view(a, view, data, indices, event_extra=None):
    widths = a['widths']
    ends = np.cumsum([0] + [widths[n] for n in NAMES])
    residual = ContextResidual(115 + int(ends[-1]) + a.get('extra_width', 0), int(ends[-1])).cuda()
    residual.load_state_dict(a['state'])
    residual.eval()
    result = {n: dict(v) for n, v in view.items()}
    for n in NAMES:
        result[n]['flow'] = view[n]['flow'].copy()
    with torch.inference_mode():
        for start in range(0, len(indices), 64):
            ii = indices[start:start + 64]
            old = joined(view, ii, 'flow')
            raw = torch.tensor(np.clip((data['flow_x'][ii] - a['scaler'].mean_) / a['scaler'].scale_, -8, 8), device='cuda', dtype=torch.float32)
            if a.get('extra_width', 0):
                assert event_extra is not None and event_extra.shape[-1] == a['extra_width']
                raw = torch.cat([raw, torch.tensor(event_extra[ii], device='cuda', dtype=torch.float32)], 2)
            mask = torch.tensor(data['flow_mask'][ii], device='cuda')
            z = (old + 0.5 * torch.tanh(residual(torch.cat([raw, old], 2), mask))).cpu().numpy()
            for j, n in enumerate(NAMES):
                result[n]['flow'][ii] = z[:, :, ends[j]:ends[j + 1]]
    return result
