"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
import torch
from scipy.special import logsumexp

def tokens(branch, raw, mask, indices, fields):
    branch.cuda().eval()
    out = np.zeros((len(indices), 32, 32), np.float32)
    valid = np.zeros((len(indices), 32), bool)
    with torch.inference_mode():
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            m = mask[ix]
            length = m.sum(1)
            x = torch.tensor(raw[ix][:, :, fields], device='cuda')
            e = branch.event['common'](x)
            packed = torch.nn.utils.rnn.pack_padded_sequence(e, torch.tensor(length), batch_first=True, enforce_sorted=False)
            h, _ = branch.sequence['common'](packed)
            h, _ = torch.nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=128)
            h = h.cpu().numpy()
            for j, count in enumerate(length):
                values = h[j, :count]
                parts = np.array_split(np.arange(count), min(count, 32))
                a = np.stack([values[p].mean(0) for p in parts])
                a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-08)
                out[start + j, :len(a)] = a
                valid[start + j, :len(a)] = True
    return (out, valid)

def similarity(q, qmask, g, gmask):
    result = np.zeros((len(q), len(g)), np.float32)
    gg = torch.tensor(g, device='cuda')
    gm = torch.tensor(gmask, device='cuda')
    with torch.inference_mode():
        for start in range(0, len(q), 12):
            x = torch.tensor(q[start:start + 12], device='cuda')
            xm = torch.tensor(qmask[start:start + 12], device='cuda')
            for offset in range(0, len(g), 64):
                y = gg[offset:offset + 64]
                ym = gm[offset:offset + 64]
                s = torch.einsum('bid,gjd->bgij', x, y)
                forward = (s.masked_fill(~ym[None, :, None], -10000.0).max(3).values * xm[:, None]).sum(2) / xm.sum(1)[:, None]
                reverse = (s.masked_fill(~xm[:, None, :, None], -10000.0).max(2).values * ym[None]).sum(2) / ym.sum(1)[None]
                result[start:start + len(x), offset:offset + len(y)] = ((forward + reverse) / 2).cpu().numpy()
    return result

def class_score(s, rows, indices):
    group = np.array([rows[i]['group'] for i in indices])
    keys = np.unique(group)
    values = np.stack([s[:, group == g].mean(1) for g in keys], axis=1)
    owner = np.array([rows[indices[np.flatnonzero(group == g)[0]]]['label'] for g in keys])
    return np.stack([logsumexp(values[:, owner == c] / 0.1, axis=1) - np.log(sum(owner == c)) if np.any(owner == c) else np.full(len(s), -100.0) for c in range(45)], axis=1)
