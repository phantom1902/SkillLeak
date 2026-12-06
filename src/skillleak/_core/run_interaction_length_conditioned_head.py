"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import time
import joblib, numpy as np, torch
from torch.nn import functional as F
from run_interaction_joint_classifier import JointHead
from pooled_skill_model import sampling_weights
from prepare_staged_collection import save, sha
TRAIN_STEPS = 800
TRAIN_SEED = 42

def fit(initial, flow, native, train, gallery, rows, candidates, physical, path):
    torch.manual_seed(TRAIN_SEED)
    net = JointHead(initial['initial']).cuda()
    net.load_state_dict(initial['state'])
    anchor = F.normalize(net.weight.detach().clone(), dim=-1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    ff = torch.tensor(flow, device='cuda')
    gg = torch.tensor(native, device='cuda')
    ph = torch.tensor(physical[:, candidates], device='cuda', dtype=torch.float32)
    y = np.array([r['label'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    fy = torch.tensor(np.searchsorted(candidates, y[train]), device='cuda')
    gy = torch.tensor(np.searchsorted(candidates, y[gallery]), device='cuda')
    fw = torch.tensor(sampling_weights(y[train], groups[train]), device='cuda', dtype=torch.float32)
    gw = torch.tensor(sampling_weights(y[gallery], groups[gallery]), device='cuda', dtype=torch.float32)
    start = time.perf_counter()
    curve = []
    for step in range(TRAIN_STEPS):
        fi = torch.multinomial(fw, 64, replacement=True)
        gi = torch.multinomial(gw, 64, replacement=True)
        f = ff[fi].clone()
        g = gg[gi].clone()
        if step % 5 == 0:
            omit = int(torch.randint(4, ()).item())
            f[:, :, omit] = 0
            g[:, :, omit] = 0
        fl = net(f)
        gl = net(g)
        loss = 0.5 * F.cross_entropy(fl + 3 * ph[fi], fy[fi], label_smoothing=0.02) + 0.5 * F.cross_entropy(gl, gy[gi], label_smoothing=0.02)
        preserve = (1 - (F.normalize(net.weight, dim=-1) * anchor).sum(-1)).mean()
        loss = loss + 0.1 * preserve
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 200 == 0:
            point = dict(step=step + 1, loss=float(loss.detach()), seconds=time.perf_counter() - start, query_used=False)
            curve.append(point)
            save(path.with_suffix('.progress.json'), point)
            print('LENGTH CONDITIONED HEAD', path.stem, point, flush=True)
    a = dict(initial)
    a.update(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, continued_steps=TRAIN_STEPS, continued_seed=TRAIN_SEED, continued_flow_ids=[rows[i]['id'] for i in train], continued_native_ids=[rows[i]['id'] for i in gallery], physical_background=True, query_logs_read=False, curve=curve, source_sha256=sha(__file__))
    joblib.dump(a, path)
    return a
