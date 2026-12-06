"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import time
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from run_interaction_crosschannel import Coexecution, NAMES
from pooled_skill_model import sampling_weights
from acisp_compatible_loss import cross_prompt_loss
from prepare_staged_collection import save

def fit(views, rows, train, known, folder, shifted, steps=1800, use_flow=True, channel_dropout=False):
    torch.manual_seed(42)
    widths = {n: views[0][n]['flow'].shape[-1] for n in NAMES}
    net = Coexecution(widths, len(known), shifted).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    xx = [{n: {kind: torch.tensor(v[n][kind][train], device='cuda') for kind in ['flow', 'native']} for n in NAMES} for v in views]
    mm = [{kind: torch.tensor(v[NAMES[0]][kind + '_mask'][train], device='cuda') for kind in ['flow', 'native']} for v in views]
    y = np.array([r['label'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    labels = torch.tensor(y[train], device='cuda')
    prompts = torch.tensor(np.unique(groups[train], return_inverse=True)[1], device='cuda')
    target = torch.tensor(np.searchsorted(known, y[train]), device='cuda')
    weight = torch.tensor(sampling_weights(y[train], groups[train]), device='cuda', dtype=torch.float32)
    curve = []
    start = time.perf_counter()
    for step in range(steps):
        net.train()
        view = step % 3
        ix = torch.multinomial(weight, 64, replacement=True)
        net.joint_remove = NAMES[int(torch.randint(4, ()).item())] if channel_dropout and step % 5 == 0 else None
        kind = 'flow' if use_flow else 'native'
        q, qc, qs = net({n: xx[view][n][kind][ix] for n in NAMES}, mm[view][kind][ix])
        g, gc, gs = net({n: xx[view][n]['native'][ix] for n in NAMES}, mm[view]['native'][ix])
        sim = q @ g.T / 0.1
        contrast = 0.5 * (cross_prompt_loss(sim, labels[ix], prompts[ix]) + cross_prompt_loss(sim.T, labels[ix], prompts[ix]))
        ce = 0.5 * (F.cross_entropy(qc, target[ix]) + F.cross_entropy(gc, target[ix]))
        groupce = sum((F.cross_entropy(s, target[ix]) for s in qs + gs)) / 8
        loss = 0.5 * ((1 - (q * g).sum(1)).mean() + contrast) + 0.1 * ce + 0.1 * groupce
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 600 == 0:
            point = dict(step=step + 1, loss=float(loss.detach()), seconds=time.perf_counter() - start, query_used=False, shifted=shifted, use_flow=use_flow, cuda_allocated=int(torch.cuda.memory_allocated()), cuda_reserved=int(torch.cuda.memory_reserved()), cuda_peak=int(torch.cuda.max_memory_allocated()))
            curve.append(point)
            save(folder / 'progress.json', point)
            print('ALLKNOWN COEXECUTION', folder.name, point, flush=True)
    a = dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, known=known, shifted=shifted, steps=steps, view_updates=steps // 3, curve=curve, train_ids=[rows[i]['id'] for i in train], query_logs_read=False, new_online_calls=0, use_flow=use_flow, shared_across_members=True, channel_dropout=channel_dropout)
    joblib.dump(a, folder / 'model.joblib')
    return a
