"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import math
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import balanced_skill_bytes as byte
from improve_skill_measurement_uncertainty import Uncertainty, features

class TaskMeasurement(nn.Module):

    def __init__(self, width, event_width, initial):
        super().__init__()
        self.uncertainty = Uncertainty(width)
        self.uncertainty.load_state_dict(initial)
        self.event = nn.Sequential(nn.Linear(event_width, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 1))
        nn.init.zeros_(self.event[-1].weight)
        nn.init.zeros_(self.event[-1].bias)

    def forward(self, x, event_x, mean, null, mask, scales, lengths, fork):
        batch, steps, width = x.shape
        weights, multiplier, _ = self.uncertainty(x.reshape(-1, width))
        weights = weights.reshape(batch, steps, 3)
        multiplier = multiplier.reshape(batch, steps, 3)
        sd = multiplier * scales
        residual = (mean[:, :, :, None] - lengths) / sd[:, :, :, None]
        lp = -math.log(math.pi * math.sqrt(3) / 2) - sd[:, :, :, None].log()
        lp = lp - 2 * torch.log1p(residual.square() / 3)
        bf = torch.logsumexp(weights[:, :, :, None] + lp, 2) - torch.logsumexp(weights + null, 2)[:, :, None]
        logits = self.event(event_x).squeeze(-1).masked_fill(~mask, -10000.0)
        prior = logits.log_softmax(1)
        pooled = torch.logsumexp(bf.masked_fill(~mask[:, :, None], -10000.0) + prior[:, :, None], 1)
        pooled = pooled.masked_fill(fork[None], 0.0)
        score = 2 * torch.tanh(pooled / 2)
        return (score, logits, weights, multiplier)

def dense(event_values, owners, ids):
    selections = [np.flatnonzero(owners == i) for i in ids]
    steps = max(map(len, selections))
    mask = np.zeros((len(ids), steps), bool)
    packed = {}
    for name, value in event_values.items():
        a = np.zeros((len(ids), steps, *value.shape[1:]), np.float32)
        for i, rows in enumerate(selections):
            a[i, :len(rows)] = value[rows]
            mask[i, :len(rows)] = True
        packed[name] = a
    packed['mask'] = mask
    return packed

def event_data(initial, banks, reply, hist):
    predictions = [byte.predict(bank['byte'], reply, hist) for bank in banks]
    raw = features(reply, predictions)
    x = initial['scaler'].transform(raw).clip(-8, 8).astype(np.float32)
    mean = np.stack([reply['response_growth'] - p[:, 0] - bias for p, bias in zip(predictions, initial['biases'])], 1)
    null = np.stack([model.score_samples(np.arcsinh(mean[:, j, None] / 1000)) - 0.5 * np.log1p((mean[:, j] / 1000) ** 2) - np.log(1000) for j, model in enumerate(initial['nulls'])], 1)
    residual = mean.mean(1)
    extra = np.c_[np.sign(residual) * np.log1p(abs(residual)) / 10, np.sign(reply['response_growth']) * np.log1p(abs(reply['response_growth'])) / 10]
    return dict(x=x, event_x=np.c_[x, extra].astype(np.float32), mean=mean, null=null)

def fit(args, folder, initial, banks):
    m, _, reply, owners, hist = joblib.load(_release_paths.resolve('skill-balanced-20261130/aligned-inputs.joblib'))
    labels = np.array([row['label'] for row in m['rows']])
    train = np.array([i for i, row in enumerate(m['rows']) if row['split'] == 'train' and row['label'] in m['known'] and (not initial['fork'][row['label']])])
    data = event_data(initial, banks, reply, hist)
    loading = (reply['teacher'][:, 2] == 1).astype(np.float32)
    matched = np.isfinite(reply['teacher'][:, 2]).astype(np.float32)
    with torch.inference_mode():
        previous = Uncertainty(data['x'].shape[1])
        previous.load_state_dict(initial['state'])
        previous.eval()
        lw, mul, _ = previous(torch.tensor(data['x']))
    data.update(loading=loading, matched=matched, anchor_weights=lw.numpy(), anchor_scale=mul.numpy())
    data = dense(data, owners, train)
    tensor = {name: torch.tensor(value, device='cuda') for name, value in data.items()}
    target = torch.tensor(labels[train], device='cuda')
    count = np.bincount(labels[train], minlength=45)
    weight = 1 / count[labels[train]]
    weight = torch.tensor(weight / weight.sum(), dtype=torch.float32, device='cuda')
    scales, lengths, fork = [torch.tensor(initial[name], device='cuda') for name in ('scales', 'lengths', 'fork')]
    torch.manual_seed(args.seed)
    net = TaskMeasurement(data['x'].shape[-1], data['event_x'].shape[-1], initial['state']).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00025, weight_decay=0.03)
    for step in range(args.steps):
        index = torch.multinomial(weight, 32, replacement=True)
        values = {name: value[index] for name, value in tensor.items()}
        score, phase, lw, sd = net(**{name: values[name] for name in ('x', 'event_x', 'mean', 'null', 'mask')}, scales=scales, lengths=lengths, fork=fork)
        positive = values['loading'].sum(1) > 0
        matched = values['matched'].bool() & values['mask']
        classification = F.cross_entropy(3 * score, target[index], label_smoothing=0.02)
        event_loss = F.cross_entropy(phase[positive], values['loading'][positive].argmax(1))
        preservation = (lw.exp() * (lw - values['anchor_weights'])).sum(-1)[values['mask']].mean()
        preservation += 0.1 * (sd - values['anchor_scale']).square()[values['mask']].mean()
        loss = args.class_weight * classification + args.phase_weight * event_loss + 0.1 * preservation
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 200 == 0:
            print('TASK MEASUREMENT', step + 1, 'class', float(classification.detach()), 'phase', float(event_loss.detach()), flush=True)
    artifact = dict(state={name: value.detach().cpu() for name, value in net.state_dict().items()}, width=data['x'].shape[-1], event_width=data['event_x'].shape[-1], seed=args.seed, steps=args.steps, class_weight=args.class_weight, phase_weight=args.phase_weight, training_ids=[m['rows'][i]['id'] for i in train], initial=initial, query_logs_input=False, real_unseen_flows_fit=False, confirmation_flows_fit=False)
    joblib.dump(artifact, folder / 'task-measurement.joblib')
    return (artifact, net)

def infer(artifact, net, banks, inputs):
    events = event_data(artifact['initial'], banks, inputs['reply'], inputs['hist'])
    data = dense(events, inputs['owners'], np.arange(len(inputs['ids'])))
    initial = artifact['initial']
    constants = {name: torch.tensor(initial[name], device='cuda') for name in ('scales', 'lengths', 'fork')}
    net.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(inputs['ids']), 32):
            values = {name: torch.tensor(value[start:start + 32], device='cuda') for name, value in data.items()}
            score = net(**values, **constants)[0]
            scores.append(score.cpu().numpy())
    return np.concatenate(scores)
