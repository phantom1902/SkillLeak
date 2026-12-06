"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import copy, time
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
import interaction_shared_attributes as common
import interaction_observation_calibration as calibration
from pooled_skill_model import sampling_weights
from acisp_compatible_loss import cross_prompt_loss
from balanced_skill_model import geometry_loss
from prepare_staged_collection import save

def crossfit_targets(initial, data, rows, train, folder):
    path = folder / 'crossfit-targets.joblib'
    if path.exists():
        return joblib.load(path)
    y = np.array([r['label'] for r in rows])
    group = np.array([r['group'] for r in rows])
    rng = np.random.default_rng(42)
    assignment = {}
    for c in np.unique(y[train]):
        groups = np.unique(group[train[y[train] == c]])
        rng.shuffle(groups)
        for k, part in enumerate(np.array_split(groups, 3)):
            for g in part:
                assignment[g] = k
    bi, fi = np.where(data['pairs'][train] >= 0)
    ni = data['pairs'][train][bi, fi]
    ci = train[bi]
    base = initial['event']['native_scaler']
    native = np.clip(base.transform(data['native_x'][ci, ni][:, common.ALL_FIELDS]), -8, 8).astype(np.float32)
    target = np.zeros_like(native)
    checks = []
    session_weight = sampling_weights(y[train], group[train])
    counts = np.bincount(bi, minlength=len(train))
    weight = session_weight[bi] / np.maximum(counts[bi], 1)
    weight /= weight.sum()
    groupspec = {n: [common.ALL_FIELDS.index(i) for i in fields] for n, fields in common.FIELDS.items()}
    for k in range(3):
        held = np.array([assignment[g] == k for g in group[ci]])
        fit = ~held
        assert not set(group[ci[fit]]) & set(group[ci[held]])
        fs = StandardScaler().fit(data['flow_x'][ci[fit], fi[fit]])
        ns = StandardScaler().fit(data['native_x'][ci[fit], ni[fit]][:, common.ALL_FIELDS])
        fx = np.clip(fs.transform(data['flow_x'][ci[fit], fi[fit]]), -8, 8).astype(np.float32)
        ny = np.clip(ns.transform(data['native_x'][ci[fit], ni[fit]][:, common.ALL_FIELDS]), -8, 8).astype(np.float32)
        torch.manual_seed(42 + k)
        net = common.EventPredictor(data['flow_x'].shape[-1]).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
        xx = torch.tensor(fx, device='cuda')
        tt = torch.tensor(ny, device='cuda')
        ww = torch.tensor(weight[fit] / weight[fit].sum(), device='cuda', dtype=torch.float32)
        for step in range(1000):
            ix = torch.multinomial(ww, 128, replacement=True)
            p = net(xx[ix])
            loss = sum((F.smooth_l1_loss(p[:, j], tt[ix][:, j]) for j in groupspec.values())) / 3
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
        net.eval()
        hx = np.clip(fs.transform(data['flow_x'][ci[held], fi[held]]), -8, 8).astype(np.float32)
        with torch.inference_mode():
            p = net(torch.tensor(hx, device='cuda')).cpu().numpy()
        target[held] = np.clip((ns.inverse_transform(p) - base.mean_) / base.scale_, -8, 8)
        checks.append(dict(part=k, fit_groups=len(set(group[ci[fit]])), held_groups=len(set(group[ci[held]])), overlap=0, held_events=int(held.sum())))
        print('cross-prompt event teachers', folder.name, k, len(hx), flush=True)
    result = dict(native=native, target=target, weight=weight, checks=checks)
    joblib.dump(result, path)
    save(folder / 'crossfit-teacher-contract.json', dict(checks=checks, training_event_sample_rule='equal classes, equal task groups, equal repeats, equal events within repeat', original_initial_event_predictor_frozen=True, actual_unseen_flow_used=False, query_logs_read=False, new_online_calls=0))
    return result

def fit(initial, data, rows, train, query, gallery, folder, scoring, steps=800, fixed_step=False):
    targets = crossfit_targets(initial, data, rows, train, folder)
    torch.manual_seed(42)
    obs = calibration.Observation(len(common.ALL_FIELDS)).cuda()
    opt = torch.optim.AdamW(obs.parameters(), lr=0.001, weight_decay=0.02)
    xx = torch.tensor(targets['native'], device='cuda')
    tt = torch.tensor(targets['target'], device='cuda')
    ww = torch.tensor(targets['weight'], device='cuda', dtype=torch.float32)
    for step in range(600):
        ix = torch.multinomial(ww, 128, replacement=True)
        p = obs(xx[ix])
        loss = 0
        for fields in common.FIELDS.values():
            j = [common.ALL_FIELDS.index(i) for i in fields]
            loss += F.smooth_l1_loss(p[:, j], tt[ix][:, j]) + 0.1 * ((p[:, j] - xx[ix][:, j]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(obs.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    observation = {k: v.detach().cpu().clone() for k, v in obs.state_dict().items()}
    teacher, raw = common.restore(initial, data, np.unique(np.r_[train, query]))
    old = calibration.transform(initial.get('observation'), raw)
    x = calibration.transform(observation, raw)
    known = initial['known']
    net = common.SharedSequence(len(known)).cuda()
    net.load_state_dict(initial['state'])
    teacher.cuda().eval()
    best = copy.deepcopy(initial['state'])
    bestobs = initial.get('observation')
    beststep = 0
    curve = []
    if not fixed_step:
        best_rank, point = calibration.evaluate(teacher, old, rows, train, query, gallery, known, scoring)
        curve = [dict(step=0, criterion=best_rank[0], harmonic=best_rank[1], **point)]
    y = np.array([r['label'] for r in rows])
    group = np.array([r['group'] for r in rows])
    xs = {k: torch.tensor(v[train], device='cuda') for k, v in x.items()}
    xo = {k: torch.tensor(v[train], device='cuda') for k, v in old.items()}
    target = torch.tensor(np.searchsorted(known, y[train]), device='cuda')
    labels = torch.tensor(y[train], device='cuda')
    prompts = torch.tensor(np.unique(group[train], return_inverse=True)[1], device='cuda')
    weights = torch.tensor(sampling_weights(y[train], group[train]), device='cuda', dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.02)
    ema = {n: 1.0 for n in common.FIELDS}
    start = time.perf_counter()
    for step in range(steps):
        net.train()
        ix = torch.multinomial(weights, 64, replacement=True)
        losses = []
        for name, fields in common.FIELDS.items():
            j = [common.ALL_FIELDS.index(i) for i in fields]
            branch = net.branches[name]
            q, qc, qr, qt = branch(xs['flow'][ix][:, :, j], xs['flow_mask'][ix], 'common')
            g, gc, gr, gt = branch(xs['native'][ix][:, :, j], xs['native_mask'][ix], 'common')
            with torch.no_grad():
                oq = teacher.branches[name](xo['flow'][ix][:, :, j], xo['flow_mask'][ix], 'common')[0]
                og = teacher.branches[name](xo['native'][ix][:, :, j], xo['native_mask'][ix], 'common')[0]
            sim = q @ g.T / 0.1
            contrast = 0.5 * (cross_prompt_loss(sim, labels[ix], prompts[ix]) + cross_prompt_loss(sim.T, labels[ix], prompts[ix]))
            loss = 0.5 * ((1 - (q * g).sum(1)).mean() + contrast) + 0.1 * (F.cross_entropy(qc, target[ix]) + F.cross_entropy(gc, target[ix]))
            loss += 0.15 * (qr + gr + geometry_loss(q, qt) + geometry_loss(g, gt)) + 0.1 * ((1 - (q * oq).sum(1)).mean() + (1 - (g * og).sum(1)).mean())
            ema[name] = 0.99 * ema[name] + 0.01 * float(loss.detach())
            losses.append(loss / max(ema[name], 0.05))
        loss = sum(losses) / len(losses)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 200 == 0 or step == steps - 1:
            if fixed_step:
                point = dict(step=step + 1, seconds=time.perf_counter() - start, validation_used=False, loss=float(loss.detach()))
                curve.append(point)
                save(folder / 'progress.json', point)
                print('fixed crossfit observation refit', point, flush=True)
                if step == steps - 1:
                    best = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
                    bestobs = observation
                    beststep = step + 1
                continue
            rank, point = calibration.evaluate(net, x, rows, train, query, gallery, known, scoring)
            point = dict(step=step + 1, criterion=rank[0], harmonic=rank[1], seconds=time.perf_counter() - start, **point)
            curve.append(point)
            save(folder / 'progress.json', point)
            print('crossfit observation fixed scoring', folder.name, point, flush=True)
            if rank > best_rank:
                best_rank = rank
                best = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
                bestobs = observation
                beststep = step + 1
    artifact = dict(initial, state=best, observation=bestobs, crossfit_curve=curve, crossfit_best_step=beststep, checkpoint_scoring=scoring, crossfit_fixed_step=fixed_step)
    joblib.dump(artifact, folder / 'model.joblib')
    return artifact
