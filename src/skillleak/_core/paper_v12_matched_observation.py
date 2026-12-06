"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
import torch
from torch import nn
from paper_v4_reliability import group_weights
from paper_v5_atomic_status import save

class Projection(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, width))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + 2 * torch.tanh(self.net(x) / 2)

def apply(artifact, native):
    net = Projection(native.shape[-1])
    net.load_state_dict(artifact['state'])
    net.eval()
    with torch.inference_mode():
        return net(torch.tensor(native)).numpy()

def fit(native, flow, pairs, labels, groups, known, fields, folder, steps=600):
    if not np.isin(labels, known).all():
        raise ValueError('Unseen flow entered log observation fitting')
    bi, fi = np.where(pairs >= 0)
    ni = pairs[bi, fi]
    if not len(bi):
        raise ValueError('No paired training events')
    x, target = (native[bi, ni], flow[bi, fi])
    counts = np.bincount(bi, minlength=len(native))
    weight = group_weights(labels, groups)[bi] / counts[bi]
    weight /= weight.sum()
    torch.manual_seed(42)
    net = Projection(native.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    x, target = (torch.tensor(x), torch.tensor(target))
    weight = torch.tensor(weight, dtype=torch.float32)
    gen = torch.Generator().manual_seed(42)
    curve = []
    for step in range(steps):
        ix = torch.multinomial(weight, 128, replacement=True, generator=gen)
        output = net(x[ix])
        errors = [((output[:, c] - target[ix][:, c]) ** 2).mean() for c in fields]
        keep = (output - x[ix]).square().mean()
        loss = torch.stack(errors).mean() + 0.1 * keep
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 100 == 0 or step == steps - 1:
            point = dict(step=step + 1, loss=float(loss.detach()), mse=[float(v.detach()) for v in errors], preservation=float(keep.detach()))
            curve.append(point)
            save(folder / 'progress.json', point)
            print('MATCHED OBSERVATION', folder.parent.name, folder.name, point, flush=True)
    return dict(state=net.state_dict(), known=known, steps=steps, seed=42, fields=fields, curve=curve, paired_events=len(bi), class_identity_input=False, query_logs_read=False, new_online_calls=0)
