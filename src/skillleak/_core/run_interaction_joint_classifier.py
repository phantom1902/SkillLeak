"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import time
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from balanced_skill_model import gallery_groups, Branch
import interaction_shared_attributes as common
import interaction_observation_calibration as observation
import interaction_context_channel as context
from prepare_staged_collection import save, sha
NAMES = ['quantity', 'process', 'morphology', 'context']
WEIGHTS = np.array([0.24, 0.24, 0.12, 0.4], np.float32)

def member_vectors(base, cdata, rows, flow_indices, gallery, path):
    expected = {name: sha(base / name) for name in ['crossfit/model.joblib', 'context/model.joblib']}
    if path.exists():
        a = joblib.load(path)
        assert np.array_equal(a['flow_indices'], flow_indices) and np.array_equal(a['gallery'], gallery)
        if 'source_model_sha256' not in a:
            raise ValueError('Unversioned historical cache: retain it and use a new cache path')
        assert a['source_model_sha256'] == expected
        return a
    a = joblib.load(base / 'crossfit/model.joblib')
    c = joblib.load(base / 'context/model.joblib')
    net, x = observation.restore(a, cdata, flow_indices)
    f = common.encode(net, x, flow_indices, 'flow')
    g = common.encode(net, x, gallery, 'native')
    cx = context.representation(c['event'], cdata, flow_indices)
    net = Branch({'common': 6}, len(c['known']))
    net.load_state_dict(c['state'])
    f['context'] = context.encode(net, cx, flow_indices, 'flow')
    g['context'] = context.encode(net, cx, gallery, 'native')
    result = dict(flow=np.stack([f[n] for n in NAMES], axis=1), native=np.stack([g[n] for n in NAMES], axis=1), flow_indices=flow_indices, gallery=gallery, encoder_train_ids=a['train_ids'], source_model_sha256=expected)
    joblib.dump(result, path)
    return result

def bank(x, rows, indices, candidates):
    blocks = []
    for i in range(x.shape[1]):
        members = []
        for j in range(x.shape[2]):
            z, c = gallery_groups(x[:, i, j], rows, indices)
            members.append(z)
        blocks.append(np.stack(members, axis=1))
    out = np.stack(blocks, axis=1)
    return (out, np.searchsorted(candidates, c))

class JointHead(nn.Module):

    def __init__(self, initial):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(initial))
        self.register_buffer('initial', torch.tensor(initial))
        self.register_buffer('branch_weights', torch.tensor(WEIGHTS))

    def forward(self, x):
        weight = F.normalize(self.weight, dim=-1)
        cosine = torch.einsum('qmnd,cmnd->qcmn', x, weight)
        return 10 * (cosine * self.branch_weights[None, None, None]).sum(3).mean(2)

def fit(flow, native, rows, train, gallery, candidates, folder, seed=42, use_known_flow=True, raw_flow_runs=False):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    fg, fy = bank(flow, rows, train, candidates)
    ng, ny = bank(native, rows, gallery, candidates)
    initial = np.stack([ng[ny == c].mean(0) for c in range(len(candidates))])
    initial /= np.maximum(np.linalg.norm(initial, axis=-1, keepdims=True), 1e-08)
    net = JointHead(initial).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    raw_groups = None
    if raw_flow_runs:
        labels = np.array([rows[i]['label'] for i in train])
        groups = np.array([rows[i]['group'] for i in train])
        raw_groups = []
        for c in candidates:
            raw_groups.append([torch.tensor(flow[(labels == c) & (groups == g)], device='cuda') for g in np.unique(groups[labels == c])])
    native = [torch.tensor(ng[ny == c], device='cuda') for c in range(len(candidates))]
    flow = [torch.tensor(fg[fy == c], device='cuda') for c in range(len(candidates))]
    curve = []
    start = time.perf_counter()
    for step in range(800):
        target = torch.randint(len(candidates), (128,), device='cuda')
        xx = []
        for label in target.tolist():
            sample_flow = use_known_flow and len(flow[label]) and bool(torch.rand((), device='cuda') < 0.5)
            if sample_flow and raw_flow_runs:
                memories = raw_groups[label]
                memory = memories[torch.randint(len(memories), ()).item()]
            else:
                memory = flow[label] if sample_flow else native[label]
            xx.append(memory[torch.randint(len(memory), (), device='cuda')])
        x = torch.stack(xx)
        if step % 5 == 0:
            omit = int(torch.randint(4, ()).item())
            x = x.clone()
            x[:, :, omit] = 0
        scores = net(x)
        anchor = (1 - (F.normalize(net.weight, dim=-1) * net.initial).sum(-1)).mean()
        loss = F.cross_entropy(scores, target, label_smoothing=0.02) + 0.1 * anchor
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 200 == 0:
            point = dict(step=step + 1, loss=float(loss.detach()), seconds=time.perf_counter() - start, query_used=False)
            curve.append(point)
            save(folder / 'progress.json', point)
            print('JOINT ALLKNOWN READOUT', folder.name, point, flush=True)
    a = dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, initial=initial, candidates=candidates, steps=800, seed=seed, curve=curve, flow_ids=[rows[i]['id'] for i in train] if use_known_flow else [], enrollment_ids=[rows[i]['id'] for i in gallery], raw_flow_runs=raw_flow_runs, new_online_calls=0, query_logs_read=False)
    joblib.dump(a, folder / 'model.joblib')
    return a

def predict(a, x, remove=None):
    net = JointHead(a['initial'])
    net.load_state_dict(a['state'])
    net.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), 64):
            z = x[start:start + 64].copy()
            if remove is not None:
                z[:, :, remove] = 0
            values.append(net(torch.tensor(z)).numpy())
    return np.concatenate(values)
