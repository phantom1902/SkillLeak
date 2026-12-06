"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from paper_v4_reliability import group_weights
from paper_v5_atomic_status import save

class Residual(nn.Module):

    def __init__(self, width, output, kind):
        super().__init__()
        if kind not in ('pointwise', 'sequence'):
            raise ValueError(kind)
        self.kind = kind
        self.input = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU())
        if kind == 'sequence':
            self.encoder = nn.GRU(64, 64, batch_first=True, bidirectional=True)
            hidden = 128
        else:
            self.encoder = nn.Sequential(nn.Linear(64, 64), nn.SiLU())
            hidden = 64
        self.head = nn.Linear(hidden, output)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, mask):
        h = self.input(x)
        if self.kind == 'sequence':
            lengths = mask.sum(1).cpu()
            if torch.any(lengths == 0):
                raise ValueError('No observed event')
            packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            packed, _ = self.encoder(packed)
            h, _ = pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
        else:
            h = self.encoder(h)
        return 4 * torch.tanh(self.head(h) / 4) * mask.unsqueeze(-1)

def apply_residual(net, features, base, mask, device='cuda'):
    net.to(device).eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(features), 64):
            x = torch.tensor(features[start:start + 64], device=device)
            m = torch.tensor(mask[start:start + 64], device=device)
            correction = net(x, m).cpu().numpy()
            result.append(base[start:start + 64] + correction)
    return np.concatenate(result)

def fit(features, base, native, flow_mask, native_mask, pairs, labels, groups, known, fields, kind, folder, steps=600, device='cuda'):
    if not np.isin(labels, known).all():
        raise ValueError('Unseen flow entered event residual fitting')
    if np.any((pairs >= native.shape[1]) | (pairs < -1)):
        raise ValueError('Invalid paired native event')
    if not np.array_equal(flow_mask, np.arange(flow_mask.shape[1])[None] < flow_mask.sum(1)[:, None]):
        raise ValueError('Flow events must be a contiguous valid prefix')
    safe = np.maximum(pairs, 0)
    target = native[np.arange(len(native))[:, None], safe]
    supervision = flow_mask & (pairs >= 0) & native_mask[np.arange(len(native))[:, None], safe]
    keep = supervision.any(1)
    if not keep.all():
        features, base, target, flow_mask, supervision, labels, groups = [v[keep] for v in (features, base, target, flow_mask, supervision, labels, groups)]
    if not len(features):
        raise ValueError('No supervised training sessions')
    torch.manual_seed(42)
    net = Residual(features.shape[-1], base.shape[-1], kind).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.02)
    x, old, truth, mask, sm = [torch.tensor(v, device=device) for v in (features, base, target, flow_mask, supervision)]
    sampler = torch.tensor(group_weights(labels, groups), dtype=torch.float32)
    generator = torch.Generator(device='cpu').manual_seed(42)
    curve = []
    for step in range(steps):
        net.train()
        ix = torch.multinomial(sampler, 16, replacement=True, generator=generator).to(device)
        residual = net(x[ix], mask[ix])
        prediction = old[ix] + residual
        errors = []
        for columns in fields:
            event_error = ((prediction[:, :, columns] - truth[ix][:, :, columns]) ** 2).mean(-1)
            errors.append(((event_error * sm[ix]).sum(1) / sm[ix].sum(1).clamp_min(1)).mean())
        preservation = ((residual.square().mean(-1) * mask[ix]).sum(1) / mask[ix].sum(1).clamp_min(1)).mean()
        loss = torch.stack(errors).mean() + 0.1 * preservation
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 100 == 0 or step == steps - 1:
            point = dict(step=step + 1, loss=float(loss.detach()), regression=[float(v.detach()) for v in errors], preservation=float(preservation.detach()))
            curve.append(point)
            save(folder / 'progress.json', point)
            print('EVENT RESIDUAL', folder.parent.name, kind, point, flush=True)
    artifact = dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, kind=kind, input_width=features.shape[-1], output_width=base.shape[-1], steps=steps, seed=42, fields=fields, known=known, curve=curve, fitted_device=device, sampling_device='cpu', sampling_seed=42, class_identity_input=False, query_logs_read=False, new_online_calls=0)
    return (artifact, net.cpu().eval())
