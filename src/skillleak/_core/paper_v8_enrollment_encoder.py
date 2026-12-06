"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from acisp_compatible_loss import cross_prompt_loss
from paper_v4_reliability import group_weights
from paper_v5_atomic_status import save

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-08)

def encode(branch, x, mask, device='cuda'):
    branch.to(device).eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), 64):
            values.append(branch(torch.tensor(x[start:start + 64], device=device), torch.tensor(mask[start:start + 64], device=device), 'common')[0].cpu().numpy())
    return np.concatenate(values)

def fit(branch, flow, flow_mask, native, native_mask, flow_labels, native_labels, flow_groups, native_groups, paired_native, old_flow, old_native, known, output, steps=600, device='cuda'):
    if not np.isin(flow_labels, known).all():
        raise ValueError('Actual unseen or encoder-held flow entered branch fitting')
    if len(paired_native) != len(flow) or not np.array_equal(native_labels[paired_native], flow_labels):
        raise ValueError('Training cross-side pairs do not match')
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    net = copy.deepcopy(branch).to(device)
    initial = np.stack([unit(np.mean([old_native[(native_labels == c) & (native_groups == g)].mean(0) for g in np.unique(native_groups[native_labels == c])], 0)) for c in range(45)])
    head = nn.Parameter(torch.tensor(initial, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(list(net.parameters()) + [head], lr=0.0002, weight_decay=0.02)
    q, gm, nt, nm, q0, n0 = [torch.tensor(v, device=device) for v in (flow, flow_mask, native, native_mask, old_flow, old_native)]
    y = torch.tensor(flow_labels, device=device)
    ny = torch.tensor(native_labels, device=device)
    code = {g: i for i, g in enumerate(sorted(set(flow_groups) | set(native_groups)))}
    fg = np.array([code[g] for g in flow_groups])
    ng = np.array([code[g] for g in native_groups])
    pg = torch.tensor(fg, device=device)
    ngt = torch.tensor(ng, device=device)
    sampler = torch.tensor(group_weights(flow_labels, flow_groups), dtype=torch.float32, device=device)
    classes = np.arange(45)
    by_class = {c: [np.flatnonzero((native_labels == c) & (ng == g)) for g in np.unique(ng[native_labels == c])] for c in classes}
    if any((not groups for groups in by_class.values())):
        raise ValueError('Enrollment must cover all45 candidates')
    curve = []
    for step in range(steps):
        net.train()
        ix = torch.multinomial(sampler, 64, replacement=True)
        qi = ix.cpu().numpy()
        pi = np.asarray(paired_native)[qi]
        ni = []
        for c in rng.choice(classes, 8, replace=False):
            available = by_class[c]
            for group in rng.choice(len(available), 2, replace=len(available) < 2):
                ni.extend(rng.choice(available[group], 2, replace=True))
        ni = np.asarray(ni)
        a = net(q[ix], gm[ix], 'common')[0]
        b = net(nt[pi], nm[pi], 'common')[0]
        n = net(nt[ni], nm[ni], 'common')[0]
        normal = F.normalize(head, dim=-1)
        flow_ce = F.cross_entropy(10 * a @ normal.T, y[ix], label_smoothing=0.02)
        native_ce = F.cross_entropy(10 * n @ normal.T, ny[ni], label_smoothing=0.02)
        sim = a @ b.T / 0.1
        cross = 0.5 * (cross_prompt_loss(sim, y[ix], pg[ix]) + cross_prompt_loss(sim.T, y[ix], pg[ix]))
        pair = (1 - (a * b).sum(-1)).mean()
        native_contrast = cross_prompt_loss(n @ n.T / 0.1, ny[ni], ngt[ni])
        keep = ((1 - (a * q0[ix]).sum(-1)).mean() + (1 - (n * n0[ni]).sum(-1)).mean()) / 2
        loss = 0.25 * flow_ce + 0.25 * native_ce + 0.35 * (pair + cross) / 2 + 0.15 * native_contrast + 0.2 * keep
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(net.parameters()) + [head], 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 100 == 0:
            point = dict(step=step + 1, loss=float(loss.detach()), flow_ce=float(flow_ce.detach()), native_ce=float(native_ce.detach()), preservation=float(keep.detach()))
            curve.append(point)
            save(output / 'progress.json', point)
            print('ENROLLMENT ENCODER', output.parent.name, output.name, point, flush=True)
    artifact = dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, training_head=head.detach().cpu(), known=known, width=flow.shape[-1], steps=steps, seed=42, curve=curve, native_classes=45, input_stage='frozen shared-coordinate event predictions and training-role native coordinates', query_logs_read=False, new_online_calls=0)
    net.cpu()
    return (artifact, net.eval())
