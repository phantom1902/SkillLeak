"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import copy
import gc
import io
import os
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from paper_validation_main import member_inputs
from paper_v3_grouped_train import verifier_arrays
from paper_v9_event_sequence import Residual, apply_residual
from paper_v12_matched_observation import apply as project_native
from paper_v4_reliability import predict_gate
from paper_v5_atomic_status import save
from paper_v12_runtime import anonymous_data
from run_interaction_multivector import tokens
from improve_skill_sequence_verifier import Verifier, score_arrays
from run_paper_v9_event_sequence import V8, ROOT, features, coordinates, NAMES
V11 = Path(_release_paths.resolve('skill-paper-v11-20261203'))
V12 = Path(_release_paths.resolve('skill-paper-v12-20261203'))
LOCAL = ROOT / 'results/skill-paper-v19-local-verifier-20261203'

def status(stage, **kwargs):
    save(LOCAL / 'status.json', dict(status='running', stage=stage, pid=os.getpid(), new_online_calls=0, **kwargs))

def current_flow_tokens(bank, raw, fold):
    data = anonymous_data(dict(data=raw, reply={}))
    out = []
    for j, member in enumerate(bank['members']):
        indices = np.arange(len(data['flow_x']))
        net, _, ctx, view = member_inputs(member['artifact'], member['context_artifact'], data, indices)
        base = coordinates(view, 'flow')
        artifact = joblib.load(V11 / f'fold{fold}/member{j}/model.joblib')
        residual = Residual(artifact['input_width'], artifact['output_width'], 'sequence')
        residual.load_state_dict(artifact['state'])
        pred = apply_residual(residual, features(data['flow_x'], base, member['artifact']), base, data['flow_mask'])
        branches = dict(net.branches, context=ctx)
        local = {}
        for k, n in enumerate(NAMES):
            branch = copy.deepcopy(branches[n])
            branch.load_state_dict(joblib.load(V8 / f'fold{fold}/member{j}' / n / 'model.joblib')['state'])
            value = pred[:, :, artifact['fields'][k]]
            local[n] = tokens(branch, value, data['flow_mask'], indices, list(range(value.shape[-1])))
        out.append(local)
        del net, ctx, residual, pred
        gc.collect()
        torch.cuda.empty_cache()
    return out

def current_native_tokens(bank, data, fold):
    gallery = np.asarray(bank['gallery_indices'])
    train = np.asarray(bank['train_indices'])
    pos = np.searchsorted(gallery, train)
    compact = {k: data[k][gallery] for k in ('flow_x', 'flow_mask', 'native_x', 'native_mask', 'pairs')}
    out = []
    for j, member in enumerate(bank['members']):
        net, _, ctx, view = member_inputs(member['artifact'], member['context_artifact'], compact, pos)
        native = coordinates(view, 'native')
        corrected = project_native(joblib.load(V12 / f'fold{fold}/member{j}/all30/model.joblib'), native)
        decoder = joblib.load(V11 / f'fold{fold}/member{j}/model.joblib')
        branches = dict(net.branches, context=ctx)
        local = {}
        for k, n in enumerate(NAMES):
            branch = copy.deepcopy(branches[n])
            branch.load_state_dict(joblib.load(V8 / f'fold{fold}/member{j}' / n / 'model.joblib')['state'])
            value = corrected[:, :, decoder['fields'][k]]
            local[n] = tokens(branch, value, compact['native_mask'], np.arange(len(gallery)), list(range(value.shape[-1])))
        out.append(local)
        del net, ctx
        gc.collect()
        torch.cuda.empty_cache()
    return out

def prepare_arrays(bank, data, fold, folder):
    path = folder / 'training-tokens.joblib'
    if path.exists():
        a = joblib.load(path)
        assert a['train_ids'] == [bank['rows'][int(i)]['id'] for i in bank['train_indices']]
        return (a['old'], a['current'], a['labels'], a['groups'])
    status('prepare_training_tokens', fold=fold)
    old, labels, groups = verifier_arrays(bank, data)
    train = np.asarray(bank['train_indices'])
    raw = dict(flow_x=data['flow_x'][train], flow_mask=data['flow_mask'][train])
    flow = current_flow_tokens(bank, raw, fold)
    native = current_native_tokens(bank, data, fold)
    current = []
    for a, q, g in zip(old, flow, native):
        current.append(dict(a, q=np.stack([q[n][0] for n in NAMES], 1), qm=np.stack([q[n][1] for n in NAMES], 1), g=np.stack([g[n][0] for n in NAMES], 1), gm=np.stack([g[n][1] for n in NAMES], 1)))
    joblib.dump(dict(old=old, current=current, labels=labels, groups=groups, train_ids=[bank['rows'][int(i)]['id'] for i in train], query_logs_read=False), path)
    return (old, current, labels, groups)

def fit(arrays, parent_state, known, folder, steps=600):
    for a in arrays:
        if not np.isin(a['y'], known).all():
            raise ValueError('Actual unseen flow entered local matcher fitting')
        if any((len(v) == 0 for v in a['positive'])):
            raise ValueError('No cross-group positive available')
    torch.manual_seed(42)
    net = Verifier(normalized=True).cuda()
    net.load_state_dict(parent_state)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0002, weight_decay=0.05)
    gpu = [{n: torch.tensor(a[n], device='cuda') for n in ('q', 'qm', 'g', 'gm')} for a in arrays]
    rng = np.random.default_rng(42)
    curve = []
    for step in range(steps):
        net.train()
        k = int(rng.integers(3))
        a, t = (arrays[k], gpu[k])
        query = np.r_[rng.choice(np.flatnonzero(a['known']), 16), rng.choice(np.flatnonzero(~a['known']), 16)]
        selected = np.empty((32, 4), int)
        for i, q in enumerate(query):
            selected[i, 0] = rng.choice(a['positive'][q])
            selected[i, 1:] = rng.choice(a['hard'][q], 3, replace=False)
        qi, gi = (np.repeat(query, 4), selected.ravel())
        score, branch = net(t['q'][qi], t['qm'][qi], t['g'][gi], t['gm'][gi])
        target = torch.zeros(32, dtype=torch.long, device='cuda')
        loss = F.cross_entropy(score.reshape(32, 4), target)
        loss = loss + 0.25 * sum((F.cross_entropy(branch[:, i].reshape(32, 4), target) for i in range(4))) / 4
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 200 == 0:
            point = dict(step=step + 1, loss=float(loss.detach()))
            curve.append(point)
            save(folder / 'progress.json', point)
            print('V19 MATCHER', folder.parent.name, folder.name, point, flush=True)
    artifact = dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, steps=steps, seed=42, curve=curve, known=known, query_logs_read=False, actual_unseen_flow_fitted=False, class_id_input=False, new_online_calls=0)
    return (artifact, net.eval())

def score(net, bank, arrays, labels, groups, encoded, features, gate):
    x = features.copy()
    with redirect_stdout(io.StringIO()):
        x[:, :, 3] = score_arrays(SimpleNamespace(shortlist=5, exemplars=3), net, bank, arrays, labels, groups, encoded, 0.6 * x[:, :, 0] + 0.4 * x[:, :, 1])
    return predict_gate(gate, x)[0]
