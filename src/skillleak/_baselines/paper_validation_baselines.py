"""Offline E1 fitting and manifest-free scoring."""
import time

import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


SEEN_BIAS = .5
RETRIEVAL_TEMPERATURE = .1


def checked_sequence(x, mask, width):
    x, mask = np.asarray(x), np.asarray(mask)
    if x.ndim != 3 or x.shape[-1] != width or mask.shape != x.shape[:2]:
        raise ValueError("Sequence and mask shape mismatch")
    if mask.dtype != np.bool_ or not mask.any(1).all() or np.any(mask[:, 1:] & ~mask[:, :-1]):
        raise ValueError("Expected nonempty prefix masks")
    if not np.isfinite(x[mask]).all():
        raise ValueError("Nonfinite valid feature")
    return x, mask


def statistics(x, mask):
    x, mask = checked_sequence(x, mask, x.shape[-1])
    return np.stack([np.concatenate([v.mean(0), v.std(0), v.max(0)])
                     for v in (a[m].astype(np.float64) for a, m in zip(x, mask))])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def grouped_bank(x, labels, groups):
    vectors, owners = [], []
    for group in np.unique(groups):
        pick = groups == group
        owner = np.unique(labels[pick])
        if len(owner) != 1:
            raise ValueError("Registration group crosses candidate labels")
        vectors.append(x[pick].mean(0))
        owners.append(owner[0])
    return unit(np.stack(vectors)), np.array(owners)


def retrieval(query, bank, candidates):
    vectors, owners = bank
    sim = query @ vectors.T / RETRIEVAL_TEMPERATURE
    return np.stack([logsumexp(sim[:, owners == c], axis=1) - np.log((owners == c).sum())
                     for c in candidates], axis=1)


def standardized(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)


def fit_ridge(data, labels, groups, train, gallery, alpha):
    start = time.perf_counter()
    flow, native = [statistics(data[k + "_x"][idx], data[k + "_mask"][idx])
                    for k, idx in (("flow", train), ("native", gallery))]
    positions = np.searchsorted(gallery, train)
    np.testing.assert_array_equal(gallery[positions], train)
    fs = StandardScaler().fit(flow)
    ns = StandardScaler().fit(native[positions])
    model = Ridge(alpha=alpha).fit(fs.transform(flow), ns.transform(native[positions]))
    bank = grouped_bank(unit(ns.transform(native)), labels[gallery], groups[gallery])
    return dict(flow_scaler=fs, model=model, bank=bank, alpha=alpha,
                parameters=model.coef_.size + model.intercept_.size,
                seconds=time.perf_counter() - start)


def score_ridge(model, flow, mask, candidates):
    checked_sequence(flow, mask, model["flow_scaler"].n_features_in_ // 3)
    query = unit(model["model"].predict(model["flow_scaler"].transform(statistics(flow, mask))))
    return retrieval(query, model["bank"], candidates)


class Encoder(nn.Module):
    def __init__(self, width, hidden, embedding, dropout):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout))
        self.recurrent = nn.GRU(hidden, hidden, batch_first=True)
        self.output = nn.Linear(hidden, embedding)

    def forward(self, x, last):
        states, _ = self.recurrent(self.token(x))
        return F.normalize(self.output(states[torch.arange(len(x), device=x.device), last]), dim=1)


def cross_prompt_loss(logits, labels, prompts):
    same_class = labels[:, None] == labels[None, :]
    different_prompt = prompts[:, None] != prompts[None, :]
    positives = same_class & different_prompt
    allowed = ~same_class | different_prompt
    log_prob = logits.masked_fill(~allowed, -1e4).log_softmax(dim=1)
    counts = positives.sum(dim=1)
    losses = -(log_prob * positives).sum(dim=1) / counts.clamp_min(1)
    return losses.sum() / (counts > 0).sum().clamp_min(1)


def tensors(x, mask, scaler, device):
    x, mask = checked_sequence(x, mask, len(scaler.mean_))
    scaled = np.zeros(x.shape, dtype=np.float32)
    scaled[mask] = np.clip(scaler.transform(x[mask]), -8, 8)
    length = mask.sum(1)
    return torch.from_numpy(scaled[:, :length.max()]).to(device), torch.from_numpy(length - 1).to(device)


@torch.inference_mode()
def embed(net, x, mask, scaler, device):
    net.eval()
    vectors = []
    for start in range(0, len(x), 64):
        part = slice(start, start + 64)
        vectors.append(net(*tensors(x[part], mask[part], scaler, device)).cpu().numpy())
    return np.concatenate(vectors)


def fit_neural(data, labels, groups, prompts, train, gallery, known, config, device, seed=42):
    start = time.perf_counter()
    torch.manual_seed(seed)
    modes = ("flow", "native")
    shape = {k: data[k + "_x"].shape[-1] for k in modes}
    args = [config[k] for k in ("hidden", "embedding", "dropout")]
    encoders = nn.ModuleDict({k: Encoder(shape[k], *args) for k in modes}).to(device)
    classifier = nn.Linear(config["embedding"], len(known)).to(device)
    params = list(encoders.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=.02)
    scales, prepared = {}, {}
    for k in modes:
        x, m = checked_sequence(data[k + "_x"][train], data[k + "_mask"][train], shape[k])
        scales[k] = StandardScaler().fit(x[m])
        prepared[k] = tensors(x, m, scales[k], device)
    expected = np.unique(labels[train])
    np.testing.assert_array_equal(known, expected)
    selected = np.searchsorted(known, labels[train])
    target = torch.from_numpy(selected).to(device)
    prompt_ids = torch.from_numpy(np.unique(prompts[train], return_inverse=True)[1]).to(device)
    _, by_group, repeats = np.unique(groups[train], return_inverse=True, return_counts=True)
    group_counts = np.bincount(selected, weights=1 / repeats[by_group])
    weights = torch.as_tensor(1 / (repeats[by_group] * group_counts[selected]), dtype=torch.float32, device=device)
    for step in range(config["steps"]):
        batch = torch.multinomial(weights, 64, replacement=True)
        q, g = [encoders[k](prepared[k][0][batch], prepared[k][1][batch]) for k in modes]
        logits = q @ g.T / config["temperature"]
        loss = .5 * (cross_prompt_loss(logits, target[batch], prompt_ids[batch])
                     + cross_prompt_loss(logits.T, target[batch], prompt_ids[batch]))
        loss += .5 * (F.cross_entropy(classifier(q), target[batch])
                      + F.cross_entropy(classifier(g), target[batch]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 300 == 0:
            print(f"  step {step + 1}/{config['steps']} loss={loss.item():.4f}", flush=True)
    banks = {}
    for k, idx in (("flow", train), ("native", gallery)):
        z = embed(encoders[k], data[k + "_x"][idx], data[k + "_mask"][idx], scales[k], device)
        banks[k] = grouped_bank(z, labels[idx], groups[idx])
    return dict(known=known, config=config, seed=seed, widths=shape, banks=banks,
                flow_scaler=scales["flow"],
                flow_state={k: v.detach().cpu() for k, v in encoders["flow"].state_dict().items()},
                parameters=sum(p.numel() for p in params),
                inference_parameters=sum(p.numel() for p in encoders["flow"].parameters()),
                seconds=time.perf_counter() - start)


def score_neural(model, flow, mask, candidates, device):
    options = model["config"]
    encoder = Encoder(model["widths"]["flow"], options["hidden"], options["embedding"], options["dropout"])
    encoder.load_state_dict(model["flow_state"])
    query = embed(encoder.to(device), flow, mask, model["flow_scaler"], device)
    score = retrieval(query, model["banks"]["native"], candidates)
    covered = np.isin(candidates, model["known"])
    score[:, covered] = retrieval(query, model["banks"]["flow"], candidates[covered])
    result = standardized(score)
    result[:, covered] -= SEEN_BIAS
    return result


def fuse(execution, length, weight):
    if execution.shape != length.shape or not np.isfinite(length).all():
        raise ValueError("Invalid Laplace scores or candidate alignment")
    return (1 - weight) * standardized(execution) + weight * standardized(length)


def score_frozen(bank, flow_x, flow_mask, length_scores, device="cpu"):
    """Score frozen B1-B5 from flow sequences and matching physical Laplace scores."""
    c = bank["candidates"]
    score = {"B1": np.asarray(length_scores), "B2": score_ridge(bank["ridge"], flow_x, flow_mask, c)}
    score["B3"] = score_neural(bank["single"], flow_x, flow_mask, c, device)
    score["B4"] = np.mean([score_neural(member, flow_x, flow_mask, c, device)
                           for member in bank["members"]], axis=0)
    score["B5"] = fuse(score["B4"], score["B1"], bank["length_weight"])
    return score
