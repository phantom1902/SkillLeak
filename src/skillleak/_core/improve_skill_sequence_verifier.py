"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
from improve_skill_generalization_8575 import OUT, FROZEN
from paper_validation_main import member_inputs, member_tokens
NAMES = ('quantity', 'process', 'morphology', 'context')

class Verifier(nn.Module):

    def __init__(self, normalized=False):
        super().__init__()
        self.normalized = normalized
        self.conv = nn.Sequential(nn.Conv2d(8 if normalized else 4, 32, 3, padding=1, groups=4), nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1, groups=4), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(64, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.1), nn.Linear(32, 1))
        self.branches = nn.ModuleList([nn.Linear(16, 1) for _ in range(4)])

    def forward(self, q, qm, g, gm):
        similarity = torch.einsum('bcid,bcjd->bcij', q, g)
        mask = qm[:, :, :, None] & gm[:, :, None, :]
        if self.normalized:
            count = mask.sum((2, 3), keepdim=True).clamp_min(1)
            mean = (similarity * mask).sum((2, 3), keepdim=True) / count
            variance = ((similarity - mean).square() * mask).sum((2, 3), keepdim=True) / count
            centered = ((similarity - mean) / (variance + 0.0001).sqrt()).clamp(-4, 4) / 4
            features = torch.stack((similarity * mask, centered * mask), dim=2).flatten(1, 2)
        else:
            features = similarity * mask
        h = self.conv(features)
        hm = mask.repeat_interleave(8, dim=1)
        mean = (h * hm).sum((2, 3)) / hm.sum((2, 3)).clamp_min(1)
        peak = h.masked_fill(~hm, -10000.0).amax((2, 3))
        local = torch.stack([head(torch.cat((mean[:, i * 8:(i + 1) * 8], peak[:, i * 8:(i + 1) * 8]), 1)).squeeze(-1) for i, head in enumerate(self.branches)], 1)
        return (local.mean(1) + 0.25 * self.fuse(torch.cat((mean, peak), 1)).squeeze(-1), local)

def all_train_tokens(bank):
    cache = OUT / 'verifier-pseudounseen-training-tokens.joblib'
    if cache.exists():
        cached = joblib.load(cache)
        np.testing.assert_array_equal(cached['indices'], bank['train_indices'])
        return cached['members']
    _, raw = joblib.load(_release_paths.resolve('skill-interaction-representation-20261201/request-context-inputs.joblib'))
    indices = bank['train_indices']
    n = len(indices)
    data = dict(flow_x=raw['flow_x'][indices], flow_mask=raw['flow_mask'][indices], native_x=np.zeros((n, 128, 45), np.float32), native_mask=np.zeros((n, 128), bool))
    result = []
    for k, member in enumerate(bank['members']):
        support = np.searchsorted(indices, member['support_indices'])
        held = np.setdiff1d(np.arange(n), support)
        net, values, ctx, view = member_inputs(member['artifact'], member['context_artifact'], data, held)
        extra = member_tokens(net, ctx, view, held, 'flow')
        local = {}
        for name in NAMES:
            token = np.zeros((n, 32, 32), np.float32)
            mask = np.zeros((n, 32), bool)
            token[support] = member['local'][name]['flow']
            mask[support] = member['local'][name]['flow_mask']
            token[held], mask[held] = extra[name]
            if not np.isfinite(token).all() or not mask.any(1).all():
                raise ValueError('Invalid encoder-held training tokens')
            local[name] = (token, mask)
        result.append(local)
        print('PSEUDOUNSEEN TRAIN TOKENS', k, flush=True)
    joblib.dump(dict(indices=indices, members=result), cache)
    return result

def bank_arrays(bank, include_pseudounseen=False):
    values = []
    labels = np.array([bank['rows'][i]['label'] for i in bank['gallery_indices']])
    groups = np.array([bank['rows'][i]['group'] for i in bank['gallery_indices']])
    full = all_train_tokens(bank) if include_pseudounseen else None
    for k, member in enumerate(bank['members']):
        q = np.stack([full[k][n][0] if full is not None else member['local'][n]['flow'] for n in NAMES], 1)
        qm = np.stack([full[k][n][1] if full is not None else member['local'][n]['flow_mask'] for n in NAMES], 1)
        g = np.stack([member['local'][n]['native'] for n in NAMES], 1)
        gm = np.stack([member['local'][n]['native_mask'] for n in NAMES], 1)
        selected = bank['train_indices'] if include_pseudounseen else member['support_indices']
        y = np.array([bank['rows'][i]['label'] for i in selected])
        group = np.array([bank['rows'][i]['group'] for i in selected])
        support_pos = np.searchsorted(bank['train_indices'], selected)
        similarity = sum((member['vectors'][name]['flow'][support_pos] @ member['vectors'][name]['native'].T for name in NAMES)) / 4
        similarity[y[:, None] == labels[None]] = -10000.0
        hard = np.argsort(similarity, axis=1)[:, -32:]
        values.append(dict(q=q, qm=qm, g=g, gm=gm, y=y, groups=group, hard=hard, known=np.isin(y, member['known']), positive=[np.flatnonzero((labels == c) & (groups != gr)) for c, gr in zip(y, group)]))
    return (values, labels, groups)

def fit(args, folder, arrays):
    device = 'cuda'
    torch.manual_seed(args.seed)
    net = Verifier(args.normalized).to(device)
    if args.warm_start:
        previous = joblib.load(OUT / 'sequence-verifier-01/verifier.joblib')['state']
        if args.normalized:
            previous = dict(previous)
            old = previous['conv.0.weight']
            new = torch.zeros((32, 2, 3, 3))
            new[:, 0] = old[:, 0]
            previous['conv.0.weight'] = new
        net.load_state_dict(previous)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.05)
    gpu = [{name: torch.tensor(a[name], device=device) for name in ('q', 'qm', 'g', 'gm')} for a in arrays]
    rng = np.random.default_rng(args.seed)
    for step in range(args.steps):
        member = int(rng.integers(3))
        a, t = (arrays[member], gpu[member])
        if args.include_pseudounseen:
            query = np.r_[rng.choice(np.flatnonzero(a['known']), 16), rng.choice(np.flatnonzero(~a['known']), 16)]
        else:
            query = rng.integers(len(a['q']), size=32)
        selected = np.empty((32, 4), int)
        for i, q in enumerate(query):
            selected[i, 0] = rng.choice(a['positive'][q])
            selected[i, 1:] = rng.choice(a['hard'][q], 3, replace=False)
        qi = np.repeat(query, 4)
        gi = selected.ravel()
        score, branch = net(t['q'][qi], t['qm'][qi], t['g'][gi], t['gm'][gi])
        target = torch.zeros(32, dtype=torch.long, device=device)
        loss = F.cross_entropy(score.reshape(32, 4), target)
        loss += 0.25 * sum((F.cross_entropy(branch[:, i].reshape(32, 4), target) for i in range(4))) / 4
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 200 == 0:
            print('SEQUENCE VERIFIER', step + 1, float(loss.detach()), flush=True)
    artifact = dict(state={name: value.detach().cpu() for name, value in net.state_dict().items()}, seed=args.seed, steps=args.steps, class_id_input=False, real_unseen_flows_fit=False, query_logs_input=False, positive_pairs='same class, different complete prompt/fixture group', channel_auxiliary_losses=True, normalized=args.normalized, include_pseudounseen=args.include_pseudounseen)
    joblib.dump(artifact, folder / 'verifier.joblib')
    return (artifact, net)

def score(args, net, bank, arrays, labels, groups, scope):
    enc = joblib.load(FROZEN / f'{scope}-evaluation-fp32/query-encoding.joblib')['encoded']
    p = np.load(FROZEN / f'{scope}-evaluation-fp32/predictions.npz')
    baseline = np.load(OUT / 'task-measurement-02' / f'{scope}-1.0.npz')['scores']
    return (baseline, score_arrays(args, net, bank, arrays, labels, groups, enc, baseline), p)

def score_arrays(args, net, bank, arrays, labels, groups, enc, baseline):
    """Label-free query scoring; no scope name, query log or file lookup."""
    shortlist = np.argsort(baseline, axis=1)[:, -args.shortlist:]
    all_values = []
    net.eval()
    for k, (member, a) in enumerate(zip(bank['members'], arrays)):
        q = np.stack([enc['members'][k]['local'][name][0] for name in NAMES], 1)
        qm = np.stack([enc['members'][k]['local'][name][1] for name in NAMES], 1)
        global_similarity = sum((enc['members'][k]['vectors'][name] @ member['vectors'][name]['native'].T for name in NAMES)) / 4
        query_ids, gallery_ids, slots = ([], [], [])
        for i, candidates in enumerate(shortlist):
            for j, c in enumerate(candidates):
                possible = np.flatnonzero(labels == c)
                ordered = possible[np.argsort(global_similarity[i, possible])[::-1]]
                selected, used = ([], set())
                for index in ordered:
                    if groups[index] in used:
                        continue
                    selected.append(index)
                    used.add(groups[index])
                    if len(selected) == args.exemplars:
                        break
                for index in selected:
                    query_ids.append(i)
                    gallery_ids.append(index)
                    slots.append((i, j))
        values = np.empty(len(query_ids), np.float32)
        with torch.inference_mode():
            for start in range(0, len(query_ids), 192):
                qi = query_ids[start:start + 192]
                gi = gallery_ids[start:start + 192]
                inputs = [torch.tensor(x, device='cuda') for x in (q[qi], qm[qi], a['g'][gi], a['gm'][gi])]
                values[start:start + len(qi)] = net(*inputs)[0].cpu().numpy()
        gathered = np.zeros(shortlist.shape)
        for i in range(len(shortlist)):
            for j in range(args.shortlist):
                selected = np.array([index for index, slot in enumerate(slots) if slot == (i, j)])
                gathered[i, j] = logsumexp(values[selected]) - np.log(len(selected))
        all_values.append(gathered)
        print('VERIFIER SCORED member', k, flush=True)
    values = np.mean(all_values, 0)
    values -= values.mean(1, keepdims=True)
    delta = np.zeros_like(baseline)
    np.put_along_axis(delta, shortlist, 2 * np.tanh(values / 2), axis=1)
    return delta
