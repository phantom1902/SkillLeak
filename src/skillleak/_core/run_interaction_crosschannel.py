"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from run_interaction_numerical_event import NAMES

class Coexecution(nn.Module):

    def __init__(self, widths, classes, shifted=False):
        super().__init__()
        self.shifted = shifted
        self.remove = None
        self.joint_remove = None
        self.events = nn.ModuleDict({n: nn.Sequential(nn.Linear(w, 24), nn.LayerNorm(24), nn.SiLU(), nn.Linear(24, 8)) for n, w in widths.items()})
        self.group_heads = nn.ModuleDict({n: nn.Linear(16, classes) for n in widths})
        self.project = nn.Sequential(nn.Linear(448, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 128))
        self.classify = nn.Linear(128, classes)

    def forward(self, x, mask):
        count = mask.sum(1)
        length = int(count.max())
        mask = mask[:, :length]
        events, summaries, logits = ([], [], [])
        for j, n in enumerate(NAMES):
            e = F.normalize(self.events[n](x[n][:, :length]), dim=2)
            if n == self.remove:
                e = torch.zeros_like(e)
            mean = (e * mask[:, :, None]).sum(1) / count[:, None]
            peak = e.masked_fill(~mask[:, :, None], -10000.0).amax(1)
            pooled = torch.cat([mean, peak], 1)
            logits.append(self.group_heads[n](pooled) * 10)
            if n == self.joint_remove:
                pooled = torch.zeros_like(pooled)
                e = torch.zeros_like(e)
            summaries.append(pooled)
            if self.shifted:
                index = (torch.arange(length, device=e.device)[None] + (j * count // 4)[:, None]) % count[:, None]
                e = torch.gather(e, 1, index[:, :, None].expand(-1, -1, 8))
            events.append(e * mask[:, :, None])
        relations = []
        for i in range(4):
            for j in range(i + 1, 4):
                a, b = (events[i], events[j])
                covariance = torch.einsum('bti,btj->bij', a, b) / count[:, None, None]
                covariance -= (a.sum(1) / count[:, None])[:, :, None] * (b.sum(1) / count[:, None])[:, None, :]
                c = covariance.flatten(1)
                c = c.sign() * (c.abs() + 0.0001).sqrt()
                relations.append(F.normalize(c, dim=1))
        features = torch.cat(summaries + relations, 1)
        z = F.normalize(self.project(features), dim=1)
        return (z, self.classify(z) * 10, logits)

def encode(net, x, indices, kind):
    net.cuda().eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(indices), 64):
            ii = indices[start:start + 64]
            xx = {n: torch.tensor(x[n][kind][ii], device='cuda') for n in NAMES}
            mask = torch.tensor(x[NAMES[0]][kind + '_mask'][ii], device='cuda')
            values.append(net(xx, mask)[0].cpu().numpy())
    return np.concatenate(values)
