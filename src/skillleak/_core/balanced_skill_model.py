"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
from pooled_skill_model import unit

class Branch(nn.Module):

    def __init__(self, widths, classes):
        super().__init__()
        self.event = nn.ModuleDict({k: nn.Sequential(nn.Linear(d, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.1), nn.Linear(48, 32)) for k, d in widths.items()})
        self.sequence = nn.ModuleDict({k: nn.GRU(32, 32, batch_first=True) for k in widths})
        self.project = nn.ModuleDict({k: nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 64)) for k in widths})
        self.reconstruct = nn.ModuleDict({k: nn.Linear(32, d) for k, d in widths.items()})
        self.summary = nn.ModuleDict({k: nn.Linear(128, d * 2) for k, d in widths.items()})
        self.classify = nn.Linear(128, classes)

    def forward(self, x, mask, kind):
        count = mask.sum(1)
        length = int(count.max())
        x = x[:, :length]
        mask = mask[:, :length]
        e = self.event[kind](x)
        packed = nn.utils.rnn.pack_padded_sequence(e, count.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.sequence[kind](packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=length)
        mean = (h * mask[:, :, None]).sum(1) / count[:, None]
        peak = h.masked_fill(~mask[:, :, None], -10000.0).amax(1)
        context = F.normalize(torch.cat((mean, peak), 1), dim=1)
        projected = F.normalize(self.project[kind](context), dim=1)
        z = torch.cat((context, projected), 1) / 2 ** 0.5
        reconstruction = self.reconstruct[kind](e)
        denominator = count[:, None]
        rawmean = (x * mask[:, :, None]).sum(1) / denominator
        rawstd = (((x - rawmean[:, None]) ** 2 * mask[:, :, None]).sum(1) / denominator + 1e-05).sqrt()
        target = torch.cat((rawmean, rawstd), 1)
        eventloss = F.smooth_l1_loss(reconstruction[mask], x[mask])
        summaryloss = F.smooth_l1_loss(self.summary[kind](z), target)
        return (z, self.classify(z) * 10, eventloss + summaryloss, target)

def gallery_groups(embedding, rows, indices):
    group = np.array([rows[i]['group'] for i in indices])
    keys = np.unique(group)
    vectors = np.stack([unit(embedding[group == g].mean(0, keepdims=True))[0] for g in keys])
    owners = np.array([rows[indices[np.flatnonzero(group == g)[0]]]['label'] for g in keys])
    return (vectors, owners)

def retrieval(query, registered, owner, classes=45, temperature=0.1):
    cosine = query @ registered.T / temperature
    return np.stack([logsumexp(cosine[:, owner == c], 1) - np.log(sum(owner == c)) if np.any(owner == c) else np.full(len(query), -100.0) for c in range(classes)], 1)

def geometry_loss(z, target):
    target = F.normalize(target, dim=1)
    distance = target @ target.T
    return F.smooth_l1_loss(z @ z.T, distance)
