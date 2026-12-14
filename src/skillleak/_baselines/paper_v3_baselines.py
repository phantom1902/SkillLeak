"""E1 B6/B7: explicit-scope neural baselines and same-L/R score fusion.

This module never opens query native logs. Fitted indexes and enrollment indexes
are supplied by the caller. GPU execution belongs to the experiment coordinator.
See paper_v3_baselines_sources.md for the STAR architecture adaptation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from paper_validation_baselines import (
    checked_sequence, fit_neural, grouped_bank, retrieval, score_neural,
    standardized,
)


SOURCE_DIR = Path(__file__).resolve().parents[3] / "third_party/star"
STAR_SOURCES = {
    "traffic_encoder_3d.py": "750f43c01a06bbc99dc219c558d904b7c546291a86b80eee5c8e95e41ee70496",
    "logic_encoder_8d.py": "1b7cad87a110e037da5c251b47f22fdb777c3fc9d0fc98938c16ba6e56e6c076",
    "pretrain.py": "18f080f8b82e431160dab38b3848738dc55dd32b94ad8c0ce554918661743b2c",
}
STAR_DEFAULTS = dict(input_length=5000, max_events=128, hidden=128, embedding=256,
                     dropout=.1, layers=6, heads=8, channels=[32, 64, 128, 256],
                     steps=1200, batch_size=64, weight_decay=0.,
                     consistency_weight=.02, seen_bias=.5)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def official_sources():
    for name, expected in STAR_SOURCES.items():
        if sha256(SOURCE_DIR / name) != expected:
            raise ValueError("STAR source hash differs: " + name)
    return dict(STAR_SOURCES)


def atomic_dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        name = Path(temporary.name)
    try:
        joblib.dump(value, name, compress=3)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def checked_indexes(indexes, n, name):
    value = np.asarray(indexes)
    if value.ndim != 1 or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(name + " must be integer row indexes")
    if not len(value) or len(np.unique(value)) != len(value) or value.min() < 0 or value.max() >= n:
        raise ValueError(name + " indexes are empty, repeated, or out of bounds")
    return value


def checked_scope(labels, train, gallery, known):
    train = checked_indexes(train, len(labels), "train")
    gallery = checked_indexes(gallery, len(labels), "gallery")
    known = np.asarray(known)
    if not np.array_equal(known, np.unique(labels[train])):
        raise ValueError("Known classes must exactly equal fitted flow classes")
    if not np.isin(train, gallery).all():
        raise ValueError("Every paired training row must be in permitted enrollment")
    return train, gallery


def records_to_sequence(records, input_length=5000):
    """Anonymous records columns: timestamp, direction(0 up/1 down), bytes, stream.

    Connection IDs are assigned by first observation, independently per task.
    No label, log event boundary, HTTP version, IP identity, or task ID is encoded.
    """
    records = np.asarray(records, dtype=np.float64)
    if records.ndim != 2 or records.shape[1] != 4 or not len(records) or not np.isfinite(records).all():
        raise ValueError("Expected finite nonempty [time,direction,bytes,stream] records")
    if not np.isin(records[:, 1], [0, 1]).all() or np.any(records[:, 2] < 0):
        raise ValueError("Invalid record direction or byte count")
    ordered = records[np.argsort(records[:, 0], kind="stable")]
    lookup = {stream: min(i + 1, 255) for i, stream in enumerate(dict.fromkeys(ordered[:, 3]))}
    selected = ordered[:input_length]
    x = np.zeros((input_length, 3), dtype=np.float32)
    mask = np.arange(input_length) < len(selected)
    x[mask, 0] = np.where(selected[:, 1] == 0, -1, 1) * np.log1p(selected[:, 2])
    x[mask, 1] = np.log1p(np.diff(selected[:, 0], prepend=selected[0, 0]).clip(0))
    x[mask, 2] = [lookup[s] for s in selected[:, 3]]
    return x, mask


def build_traffic_cache(ids, records_root, output, input_length=5000):
    """Reuse anonymous TLS caches; reads only their `records` arrays."""
    ids = np.asarray(ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Repeated record cache IDs")
    output = Path(output)
    if output.exists():
        old = joblib.load(output)
        np.testing.assert_array_equal(old["ids"], ids)
        if old["input_length"] != input_length:
            raise ValueError("Existing traffic cache has another input length")
        if old["source_sha256"] != sha256(__file__):
            raise ValueError("Existing traffic cache has another preprocessing source")
        return old
    x = np.zeros((len(ids), input_length, 3), np.float32)
    mask = np.zeros((len(ids), input_length), bool)
    sources = {}
    for i, ident in enumerate(ids):
        path = Path(records_root) / (str(ident) + ".npz")
        with np.load(path, allow_pickle=False) as cached:
            x[i], mask[i] = records_to_sequence(cached["records"], input_length)
        sources[str(ident)] = sha256(path)
        if (i + 1) % 200 == 0 or i + 1 == len(ids):
            print(f"STAR anonymous TLS cache {i + 1}/{len(ids)}", flush=True)
    payload = dict(ids=ids, traffic_x=x, traffic_mask=mask, records_sha256=sources,
                   input_length=input_length, source_sha256=sha256(__file__),
                   query_native_logs_read=False, signed_direction="upload negative,download positive")
    atomic_dump(output, payload)
    return payload


class StarTrafficEncoder(nn.Module):
    """DF blocks from official STAR, with two continuous TLS channels + stream ID."""
    def __init__(self, config):
        super().__init__()
        self.input_length = config["input_length"]
        self.connection = nn.Embedding(256, 8, padding_idx=0)
        blocks, previous = [], 10
        for i, width in enumerate(config["channels"]):
            activation = lambda: nn.ELU(1.) if i == 0 else nn.ReLU()
            blocks.append(nn.Sequential(
                nn.Conv1d(previous, width, 8, padding="same"), nn.BatchNorm1d(width), activation(),
                nn.Conv1d(width, width, 8, padding="same"), nn.BatchNorm1d(width), activation(),
                nn.MaxPool1d(8, stride=4, padding=2), nn.Dropout(config["dropout"])))
            previous = width
        self.blocks = nn.Sequential(*blocks)
        length = self.input_length // (4 ** len(config["channels"]))
        if length < 1:
            raise ValueError("STAR input too short for the DF pooling stack")
        self.output = nn.Sequential(nn.Linear(previous * length, 512), nn.Linear(512, config["embedding"]))

    def forward(self, x, mask):
        clean = x.masked_fill(~mask[:, :, None], 0)
        flow = clean[:, :, 2].long().clamp(0, 255)
        value = torch.cat([clean[:, :, :2], self.connection(flow)], dim=2).transpose(1, 2)
        return F.normalize(self.output(self.blocks(value).flatten(1)), dim=1)


class StarLogEncoder(nn.Module):
    """Official six-layer Transformer layout, adapted from resource fields to logs."""
    def __init__(self, width, config):
        super().__init__()
        self.maximum = config["max_events"]
        self.input = nn.Linear(width, config["hidden"])
        self.position = nn.Parameter(torch.randn(1, self.maximum, config["hidden"]))
        layer = nn.TransformerEncoderLayer(config["hidden"], config["heads"],
            dim_feedforward=config["hidden"], dropout=config["dropout"], batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=config["layers"], enable_nested_tensor=False)
        self.output = nn.Sequential(nn.Linear(config["hidden"], 512), nn.Linear(512, config["embedding"]))

    def forward(self, x, mask):
        if x.shape[1] > self.maximum or not mask.any(1).all():
            raise ValueError("Invalid STAR log length/mask")
        clean = x.masked_fill(~mask[:, :, None], 0)
        value = self.input(clean) + self.position[:, :x.shape[1]]
        value = self.encoder(value, src_key_padding_mask=~mask)
        pooled = value.masked_fill(~mask[:, :, None], 0).sum(1) / mask.sum(1, keepdim=True)
        return F.normalize(self.output(pooled), dim=1)


def star_tensors(x, mask, scaler, device, traffic=False):
    x, mask = checked_sequence(x, mask, 3 if traffic else len(scaler.mean_))
    value = np.zeros_like(x, dtype=np.float32)
    if traffic:
        value[mask, :2] = scaler.transform(x[mask, :2]).clip(-8, 8)
        ids = x[mask, 2]
        if not np.equal(ids, ids.astype(int)).all() or np.any((ids < 1) | (ids > 255)):
            raise ValueError("Connection ordinals must be integers in1..255")
        value[mask, 2] = ids
    else:
        value[mask] = scaler.transform(x[mask]).clip(-8, 8)
    return torch.from_numpy(value).to(device), torch.from_numpy(mask).to(device)


@torch.inference_mode()
def star_embed(net, x, mask, scaler, device, traffic=False, batch_size=64):
    net.eval()
    result = []
    for begin in range(0, len(x), batch_size):
        end = begin + batch_size
        result.append(net(*star_tensors(x[begin:end], mask[begin:end], scaler, device, traffic)).cpu().numpy())
    return np.concatenate(result)


def same_class_consistency(z, labels):
    selected = labels[:, None] == labels[None, :]
    selected.fill_diagonal_(False)
    losses = 1 - z @ z.T
    return losses[selected].mean() if selected.any() else z.sum() * 0


def fit_star(data, labels, groups, prompts, train, gallery, known, config, device, seed=42):
    """Fixed-step STAR adaptation; checkpoint choice never reads held queries."""
    start = time.perf_counter()
    train, gallery = checked_scope(labels, train, gallery, known)
    config = {**STAR_DEFAULTS, **config}
    if data["traffic_x"].shape[1] != config["input_length"]:
        raise ValueError("Record truncation length differs from network configuration")
    if data["native_x"].shape[1] != config["max_events"]:
        raise ValueError("Log event truncation length differs from network configuration")
    sources = official_sources()
    torch.manual_seed(seed)
    encoders = nn.ModuleDict(dict(flow=StarTrafficEncoder(config),
        native=StarLogEncoder(data["native_x"].shape[-1], config))).to(device)
    classifier = nn.Linear(config["embedding"], len(known)).to(device)
    params = list(encoders.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.Adam(params, lr=config["lr"], weight_decay=config["weight_decay"])
    scales, prepared = {}, {}
    for name, prefix in (("flow", "traffic"), ("native", "native")):
        x, mask = checked_sequence(data[prefix + "_x"][train], data[prefix + "_mask"][train],
                                  3 if name == "flow" else data["native_x"].shape[-1])
        scales[name] = StandardScaler().fit(x[mask, :2] if name == "flow" else x[mask])
        prepared[name] = star_tensors(x, mask, scales[name], device, name == "flow")
    selected = np.searchsorted(known, labels[train])
    target = torch.as_tensor(selected, device=device)
    _, group_ids, repeats = np.unique(groups[train], return_inverse=True, return_counts=True)
    counts = np.bincount(selected, weights=1 / repeats[group_ids])
    weights = torch.as_tensor(1 / (repeats[group_ids] * counts[selected]), dtype=torch.float32, device=device)
    last_loss = None
    for step in range(config["steps"]):
        encoders.train()
        batch = torch.multinomial(weights, config["batch_size"], replacement=True)
        q, g = [encoders[k](*(v[batch] for v in prepared[k])) for k in ("flow", "native")]
        logits = q @ g.T / config["temperature"]
        match = torch.arange(len(batch), device=device)
        loss = .5 * (F.cross_entropy(logits, match) + F.cross_entropy(logits.T, match))
        loss += config["consistency_weight"] * same_class_consistency(q, target[batch])
        loss += F.cross_entropy(classifier(q), target[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        optimizer.step()
        last_loss = float(loss.detach())
        if (step + 1) % 300 == 0:
            print(f"STAR step{step + 1}/{config['steps']} loss={last_loss:.5f}", flush=True)
    banks = {}
    for name, prefix, indexes in (("flow", "traffic", train), ("native", "native", gallery)):
        z = star_embed(encoders[name], data[prefix + "_x"][indexes], data[prefix + "_mask"][indexes],
                       scales[name], device, name == "flow")
        banks[name] = grouped_bank(z, labels[indexes], groups[indexes])
    return dict(kind="STAR-adapted", config=config, known=np.asarray(known), seed=seed,
        width=data["native_x"].shape[-1], banks=banks, scalers=scales,
        states={name: {k: v.detach().cpu() for k, v in net.state_dict().items()} for name, net in encoders.items()},
        parameters=sum(p.numel() for p in params),
        inference_parameters=sum(p.numel() for p in encoders["flow"].parameters()),
        seconds=time.perf_counter() - start, final_loss=last_loss, star_source_sha256=sources,
        train_indices=train, gallery_indices=gallery,
        adaptations=["TLS records rather than packets", "inter-record interval replaces website protocol field",
                     "numeric45 log events replace website resource records", "no website IP augmentation",
                     "positive-pair-only consistency mask", "fixed1200 steps; no test checkpoint selection"])


def fit_generic(data, labels, groups, prompts, train, gallery, known, config, device, seed=42):
    train, gallery = checked_scope(labels, train, gallery, known)
    model = fit_neural(data, labels, groups, prompts, train, gallery, known, config, device, seed)
    return model | dict(kind="generic-GRU", train_indices=train, gallery_indices=gallery)


def score_star(model, traffic, mask, candidates, device="cpu", use_flow_support=True):
    net = StarTrafficEncoder(model["config"]).to(device)
    net.load_state_dict(model["states"]["flow"])
    q = star_embed(net, traffic, mask, model["scalers"]["flow"], device, traffic=True)
    score = retrieval(q, model["banks"]["native"], candidates)
    covered = np.isin(candidates, model["known"]) if use_flow_support else np.zeros(len(candidates), bool)
    if covered.any():
        score[:, covered] = retrieval(q, model["banks"]["flow"], candidates[covered])
    value = standardized(score)
    value[:, covered] -= model["config"]["seen_bias"]
    return value


def score_members(members, data, indexes, candidates, device="cpu"):
    if not members:
        raise ValueError("Empty baseline ensemble")
    values = []
    for model in members:
        kind = model.get("kind", "generic-GRU" if "flow_state" in model else None)
        if kind == "STAR-adapted":
            value = score_star(model, data["traffic_x"][indexes], data["traffic_mask"][indexes], candidates, device)
        elif kind == "generic-GRU":
            value = score_neural(model, data["flow_x"][indexes], data["flow_mask"][indexes], candidates, device)
        else:
            raise ValueError("Unknown baseline kind")
        values.append(value)
    return np.mean(values, axis=0)


def validate_auxiliary(auxiliary, *, ids, candidates, known, allowed_flow_ids, allowed_enrollment_ids):
    """Reject inner-fold auxiliaries fitted on pseudo-unseen or held query flow.

    Producer must enumerate every fitted dependency in fit_dependencies. All
    dependency flow/log scopes are checked, including scalers and initializers.
    """
    for key, expected in (("ids", ids), ("candidates", candidates), ("known", known)):
        if not np.array_equal(np.asarray(auxiliary[key]), np.asarray(expected)):
            raise ValueError("Auxiliary " + key + " alignment differs")
    n, c = len(ids), len(candidates)
    for key in ("L", "R"):
        value = np.asarray(auxiliary[key])
        if value.shape != (n, c) or not np.isfinite(value).all():
            raise ValueError("Invalid auxiliary " + key + " scores")
    metadata = auxiliary.get("provenance", {})
    dependencies = metadata.get("fit_dependencies", [])
    if not dependencies or metadata.get("query_logs_read") is not False:
        raise ValueError("Auxiliary fitted-dependency provenance is required")
    flow_allowed, logs_allowed = set(map(str, allowed_flow_ids)), set(map(str, allowed_enrollment_ids))
    queries = set(map(str, ids))
    for component in dependencies:
        if not component.get("name") or not component.get("sha256"):
            raise ValueError("Auxiliary dependency identity/hash is required")
        if "flow_fit_ids" not in component or "enrollment_ids" not in component:
            raise ValueError("Auxiliary dependency training scopes are required")
        flows, logs = set(map(str, component["flow_fit_ids"])), set(map(str, component["enrollment_ids"]))
        if not flows.issubset(flow_allowed) or queries.intersection(flows):
            raise ValueError("Auxiliary fit includes held/pseudo-unseen flow")
        if not logs.issubset(logs_allowed) or queries.intersection(logs):
            raise ValueError("Auxiliary enrollment includes held/query logs")
    return auxiliary


def load_auxiliary(path):
    """Load coordinator-exported scores and per-dependency scope provenance."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            result = {key: arrays[key] for key in ("ids", "candidates", "known", "L", "R")}
        result["provenance"] = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return result
    return joblib.load(path)


def fuse_same_auxiliary(execution, auxiliary, weights):
    if len(weights) != 3 or not np.isfinite(weights).all() or min(weights) < 0:
        raise ValueError("Expected nonnegative execution/L/R triplet")
    execution = np.asarray(execution)
    if execution.ndim != 2 or not np.isfinite(execution).all():
        raise ValueError("Invalid execution scores")
    if any(np.asarray(auxiliary[key]).shape != execution.shape or not np.isfinite(auxiliary[key]).all() for key in ("L", "R")):
        raise ValueError("Auxiliary score shape/candidate alignment differs")
    a, b, c = weights
    return a * standardized(execution) + b * auxiliary["L"] + c * auxiliary["R"]


def score_frozen_baselines(bank, inputs, auxiliary, device="cpu"):
    """Manifest/label-free query interface for locked B6/B7.

    `inputs` holds anonymous sequences and opaque row IDs only. Provenance
    validation is performed against the scopes frozen in the baseline bank.
    """
    validate_auxiliary(auxiliary, ids=inputs["ids"], candidates=bank["candidates"], known=bank["known"],
        allowed_flow_ids=bank["allowed_flow_ids"], allowed_enrollment_ids=bank["allowed_enrollment_ids"])
    index = np.arange(len(inputs["ids"]))
    result = {}
    for key, name in (("generic", "B6-same-LR"), ("star", "B7-STAR-adapted")):
        if key in bank:
            execution = score_members(bank[key]["members"], inputs, index, bank["candidates"], device)
            result[name] = fuse_same_auxiliary(execution, auxiliary, bank[key]["weights"])
            result[name + "-execution"] = execution
    if not result:
        raise ValueError("Frozen baseline bank contains neitherB6 norB7")
    return result


def class_harmonic(scores, truth, known, candidates):
    truth, candidates = np.asarray(truth), np.asarray(candidates)
    if scores.shape != (len(truth), len(candidates)) or not np.isfinite(scores).all():
        raise ValueError("Invalid selection score shape")
    pred = candidates[np.argmax(scores, axis=1)]
    if not np.isin(truth, candidates).all():
        raise ValueError("Selection truth absent from candidates")
    per_class = {int(c): float(np.mean(pred[truth == c] == c)) for c in np.unique(truth)}
    values = [[v for c, v in per_class.items() if (c in known) == seen] for seen in (True, False)]
    if not all(values):
        raise ValueError("Selection requires known and pseudo-unseen queries")
    s, u = [float(np.mean(v)) for v in values]
    return dict(seen_mca=s, unseen_mca=u, H_class=2 * s * u / max(s + u, 1e-12), per_class=per_class)


def select_inner(options, folded_scores, folds, labels, candidates, complexities=None):
    """Selection consumes explicitly declared validation folds; never test rows."""
    if len(options) != len(folded_scores) or not options or not folds:
        raise ValueError("Empty/mismatched inner selection")
    complexity = [0.] * len(options) if complexities is None else complexities
    if len(complexity) != len(options):
        raise ValueError("Complexity count differs")
    for fold in folds:
        if fold.get("role") != "validation" or fold.get("scope") != "known-class-inner20-10":
            raise ValueError("Selection accepts only declared known-class inner validation")
        if len(np.intersect1d(fold["query"], fold["flow_train"])):
            raise ValueError("Inner fitting and query indexes overlap")
        if np.isin(labels[fold["flow_train"]], np.setdiff1d(candidates, fold["known"])).any():
            raise ValueError("Inner fitting includes pseudo-unseen classes")
    trials = []
    for index, (option, scores) in enumerate(zip(options, folded_scores)):
        if len(scores) != len(folds):
            raise ValueError("Each option must score every inner fold")
        metrics = [class_harmonic(score, labels[f["query"]], f["known"], candidates)
                   for score, f in zip(scores, folds)]
        trials.append(dict(option=option, H_class=float(np.mean([m["H_class"] for m in metrics])),
                           complexity=float(complexity[index]), folds=metrics, option_index=index))
    selected = max(trials, key=lambda trial: (trial["H_class"], -trial["complexity"], -trial["option_index"]))
    return dict(selected=selected, trials=trials, criterion="mean inner-fold H_class; lower complexity; fixed option order",
                test_scores_used=False)
