"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from improve_skill_generalization_8575 import OUT, FROZEN
from improve_skill_sequence_verifier import Verifier

class JointVerifier(Verifier):

    def __init__(self):
        super().__init__(normalized=True)
        self.joint = nn.Sequential(nn.Conv2d(8, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 24, 3, padding=1), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(48, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.1), nn.Linear(32, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, q, qm, g, gm):
        old, branches = super().forward(q, qm, g, gm)
        if getattr(self, 'disable_joint', False):
            return (old, branches)
        similarity = torch.einsum('bcid,bcjd->bcij', q, g)
        mask = qm[:, :, :, None] & gm[:, :, None, :]
        count = mask.sum((2, 3), keepdim=True).clamp_min(1)
        mean = (similarity * mask).sum((2, 3), keepdim=True) / count
        variance = ((similarity - mean).square() * mask).sum((2, 3), keepdim=True) / count
        centered = ((similarity - mean) / (variance + 0.0001).sqrt()).clamp(-4, 4) / 4
        x = torch.cat((similarity * mask, centered * mask), 1)
        h = self.joint(x)
        valid = mask.any(1, keepdim=True)
        average = (h * valid).sum((2, 3)) / valid.sum((2, 3)).clamp_min(1)
        peak = h.masked_fill(~valid, -10000.0).amax((2, 3))
        residual = 2 * self.readout(torch.cat((average, peak), 1)).squeeze(-1).tanh()
        return (old + residual, branches)

def fit(args, arrays, labels, folder):
    torch.manual_seed(args.seed)
    net = JointVerifier().cuda()
    previous = joblib.load(OUT / 'sequence-verifier-pseudounseen-attempt2/verifier.joblib')
    missing, unexpected = net.load_state_dict(previous['state'], strict=False)
    assert not unexpected and all((k.startswith(('joint.', 'readout.')) for k in missing))
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(name.startswith(('joint.', 'readout.')))
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.0004, weight_decay=0.05)
    gpu = [{name: torch.tensor(a[name], device='cuda') for name in ('q', 'qm', 'g', 'gm')} for a in arrays]
    lengths = joblib.load(FROZEN / 'main/physical-bank.joblib')['lengths']
    rng = np.random.default_rng(args.seed)
    classes = np.unique(labels)
    curve = []
    for step in range(args.steps):
        net.eval()
        net.joint.train()
        net.readout.train()
        k = int(rng.integers(3))
        a, tensors = (arrays[k], gpu[k])
        query = np.r_[rng.choice(np.flatnonzero(a['known']), 16), rng.choice(np.flatnonzero(~a['known']), 16)]
        candidates = np.empty((32, 4), int)
        for i, q in enumerate(query):
            candidates[i, 0] = rng.choice(a['positive'][q])
            if i % 2:
                candidates[i, 1:] = rng.choice(a['hard'][q], 3, replace=False)
            else:
                others = classes[classes != a['y'][q]]
                distance = abs(np.log1p(lengths[others]) - np.log1p(lengths[a['y'][q]]))
                probability = np.exp(-distance / 0.4)
                probability /= probability.sum()
                chosen = rng.choice(others, 3, replace=False, p=probability)
                candidates[i, 1:] = [rng.choice(np.flatnonzero(labels == c)) for c in chosen]
        qi = np.repeat(query, 4)
        gi = candidates.ravel()
        inputs = [tensors[name][index] for name, index in (('q', qi), ('qm', qi), ('g', gi), ('gm', gi))]
        output, _ = net(*inputs)
        with torch.no_grad():
            old, _ = Verifier.forward(net, *inputs)
        loss = F.cross_entropy(output.reshape(32, 4), torch.zeros(32, dtype=torch.long, device='cuda'))
        loss += 0.05 * (output - old).square().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 200 == 0:
            curve.append(dict(step=step + 1, loss=float(loss.detach())))
            print('JOINT CORRESPONDENCE', curve[-1], flush=True)
    artifact = dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, curve=curve, params=vars(args), class_id_input=False, candidate_length_input=False, query_logs_input=False, encoder_frozen=True, previous_verifier_frozen=True, real_unseen_query_flows_fit=False, confirmation_flows_fit=False, fit_scope='original known30 train-role only; paired across different complete prompt groups')
    joblib.dump(artifact, folder / 'verifier.joblib')
    return net
