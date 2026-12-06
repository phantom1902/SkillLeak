"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
import torch
from torch.nn import functional as F
from paper_validation_mechanism import sampling_weights
from run_interaction_joint_classifier import JointHead

def native_continuation(initial, native, rows, gallery, candidates):
    torch.manual_seed(42)
    net = JointHead(initial['initial']).cuda()
    net.load_state_dict(initial['state'])
    anchor = F.normalize(net.weight.detach(), dim=-1)
    labels = np.asarray([rows[int(i)]['label'] for i in gallery])
    groups = np.asarray([rows[int(i)]['group'] for i in gallery])
    probabilities = sampling_weights(labels, groups)
    x = torch.tensor(native, device='cuda')
    y = torch.tensor(np.searchsorted(candidates, labels), device='cuda')
    weights = torch.tensor(probabilities, device='cuda', dtype=torch.float32)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    curve = []
    for step in range(800):
        ix = torch.multinomial(weights, 64, replacement=True)
        selected = x[ix].clone()
        if step % 5 == 0:
            selected[:, :, int(torch.randint(4, ()).item())] = 0
        loss = 0.5 * F.cross_entropy(net(selected), y[ix], label_smoothing=0.02)
        loss += 0.1 * (1 - (F.normalize(net.weight, dim=-1) * anchor).sum(-1)).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 200 == 0:
            curve.append(dict(step=step + 1, loss=float(loss.detach())))
    return dict(initial, state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, continued_steps=800, continued_seed=42, continued_flow_ids=[], continued_native_ids=[rows[int(i)]['id'] for i in gallery], physical_background=False, curve=curve)
