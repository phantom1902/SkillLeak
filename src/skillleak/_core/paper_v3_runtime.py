"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from pathlib import Path
from types import SimpleNamespace
import time
import joblib
import numpy as np
import torch
from scipy.special import logsumexp, expit
from scipy.stats import t
import balanced_skill_bytes as byte
from improve_skill_joint_reference_verifier import JointVerifier
from improve_skill_measurement_uncertainty import Uncertainty, features
from improve_skill_reply_semantics import ReplySemantic, features as semantic_features
from improve_skill_sequence_verifier import NAMES, score_arrays
from improve_skill_task_measurement import TaskMeasurement, infer
from paper_validation_main import encode_queries, score_encoded
from pooled_skill_model import standardized_scores as Z
OLD = Path(_release_paths.resolve('skill-generalization-8575-20261202'))
FROZEN = Path(_release_paths.resolve('skill-paper-validation-20261202'))
DEFAULTS = dict(main_bank=FROZEN / 'main/main-bank.joblib', task_measurement=OLD / 'task-measurement-02/task-measurement.joblib', reference_uncertainty=OLD / 'reference-evidence-01/read-uncertainty.joblib', reference_catalog=OLD / 'reference-read-catalog.joblib', reply_semantics=OLD / 'reply-semantics-01/phase-model.joblib', verifier=OLD / 'joint-reference-verifier-01/verifier.joblib', physical_bank=FROZEN / 'main/physical-bank.joblib', causal_bank=OLD / 'causal-replay-01/measurement.joblib', causal_args_bank=OLD / 'causal-replay-args-01/measurement.joblib')

def reference_scores(a, banks, catalog, semantic, inputs, read_weight=0.5):
    """Same frozen reference likelihood as the retained model, explicit paths."""
    records = catalog['records']
    n = len(inputs['ids'])
    if not records:
        return np.zeros((n, 45), np.float64)
    lengths = np.array([r['size'] for r in records])
    labels = np.array([r['label'] for r in records])
    frequency = np.array([r['frequency'] for r in records])
    ps = [byte.predict(bank['byte'], inputs['reply'], inputs['hist']) for bank in banks]
    raw = features(inputs['reply'], ps)
    x = a['scaler'].transform(raw).clip(-8, 8).astype(np.float32)
    net = Uncertainty(x.shape[-1])
    net.load_state_dict(a['state'])
    net.eval()
    with torch.inference_mode():
        logw, multiplier, _ = net(torch.tensor(x))
    logw = logw.numpy()
    sd = multiplier.numpy() * a['scales']
    means = np.stack([inputs['reply']['response_growth'] - p[:, 0] - bias for p, bias in zip(ps, a['biases'])], 1)
    null = np.stack([model.score_samples(np.arcsinh(means[:, j, None] / 1000)) - 0.5 * np.log1p((means[:, j] / 1000) ** 2) - np.log(1000) for j, model in enumerate(a['nulls'])], 1)
    sx = semantic['scaler'].transform(semantic_features(inputs['reply'], ps[1])).clip(-8, 8).astype(np.float32)
    semantic_net = ReplySemantic(semantic['width'])
    semantic_net.load_state_dict(semantic['state'])
    semantic_net.eval()
    read = []
    with torch.inference_mode():
        for start in range(0, len(sx), 256):
            p, _ = semantic_net(torch.tensor(sx[start:start + 256]), torch.tensor(inputs['reply']['response_sequence'][start:start + 256]))
            read.append(p[:, 1].numpy())
    probability = expit(np.concatenate(read))
    result = np.zeros((n, 45), np.float64)
    for q in range(n):
        selected = np.flatnonzero(inputs['owners'] == q)
        lp = t.logpdf(means[selected, :, None] - lengths, 3, scale=sd[selected, :, None])
        bf = logsumexp(logw[selected, :, None] + lp, axis=1) - logsumexp(logw[selected] + null[selected], axis=1)[:, None]
        prior = (1 - read_weight) / len(selected) + read_weight * probability[selected] / max(probability[selected].sum(), 1e-12)
        anchor = logsumexp(bf + np.log(prior[:, None]), axis=0)
        for c in range(45):
            valid = labels == c
            if valid.any():
                value = logsumexp(anchor[valid] + np.log(frequency[valid])) - np.log(frequency[valid].sum())
                result[q, c] = np.logaddexp(0, value)
    return result

class CurrentModel:

    def __init__(self, bundle=None):
        self.paths = {**DEFAULTS, **(bundle or {})}
        self.artifacts = {key: joblib.load(path) for key, path in self.paths.items()}
        self.bank = self.artifacts['main_bank']
        self.candidates = self.bank['candidates']
        self.known = self.bank['known']
        np.testing.assert_array_equal(self.candidates, np.arange(45))
        self.catalog = self.artifacts['reference_catalog']
        self.banks = [self.artifacts[n] for n in ('physical_bank', 'causal_bank', 'causal_args_bank')]
        self.ma = self.artifacts['task_measurement']
        self.measure = TaskMeasurement(self.ma['width'], self.ma['event_width'], self.ma['initial']['state']).cuda()
        self.measure.load_state_dict(self.ma['state'])
        self.measure.eval()
        self.verifier = JointVerifier().cuda()
        self.verifier.load_state_dict(self.artifacts['verifier']['state'])
        self.verifier.eval()
        self.arrays = [dict(g=np.stack([m['local'][n]['native'] for n in NAMES], 1), gm=np.stack([m['local'][n]['native_mask'] for n in NAMES], 1)) for m in self.bank['members']]
        self.labels = np.array([self.bank['rows'][int(i)]['label'] for i in self.bank['gallery_indices']])
        self.groups = np.array([self.bank['rows'][int(i)]['group'] for i in self.bank['gallery_indices']])
        self.params = SimpleNamespace(shortlist=5, exemplars=3)

    def score(self, inputs, encoded=None, controls=False, use_flow_support=True):
        ids = np.asarray(inputs['ids'])
        n = len(ids)
        if 'teacher' in inputs['reply'] and np.isfinite(inputs['reply']['teacher']).any():
            raise ValueError('Query inference must not include log-derived teachers')
        start = time.perf_counter()
        if encoded is None:
            encoded = encode_queries(self.bank, inputs['data'], inputs['event_hist'])
        encoding = time.perf_counter()
        parts = score_encoded(self.bank, encoded, use_flow_support=use_flow_support)
        execution = time.perf_counter()
        L = infer(self.ma, self.measure, self.banks, inputs)
        measurement = time.perf_counter()
        R = reference_scores(self.artifacts['reference_uncertainty'], self.banks, self.catalog, self.artifacts['reply_semantics'], inputs)
        references = time.perf_counter()
        base = 0.6 * Z(parts['execution']) + 0.4 * L
        V = score_arrays(self.params, self.verifier, self.bank, self.arrays, self.labels, self.groups, encoded, base)
        verification = time.perf_counter()
        scores = dict(M=base + 0.15 * R + 0.2 * V)
        if controls:
            self.verifier.disable_joint = True
            try:
                parent = score_arrays(self.params, self.verifier, self.bank, self.arrays, self.labels, self.groups, encoded, base)
            finally:
                self.verifier.disable_joint = False
            scores.update(remove_new_joint=base + 0.15 * R + 0.2 * parent, remove_R=base + 0.2 * V, remove_V=base + 0.15 * R, remove_L_score=0.6 * Z(parts['execution']) + 0.15 * R + 0.2 * V, remove_E_score=0.4 * L + 0.15 * R + 0.2 * V, E_only=parts['execution'], L_only=L, E_plus_L=base)
        for name, value in scores.items():
            if value.shape != (n, 45) or not np.isfinite(value).all():
                raise ValueError('Invalid score ' + name)
        return dict(scores=scores, components=dict(E=parts['execution'], L=L, R=R, V=V, **{k: parts[k] for k in ('four', 'relation', 'head', 'local')}), encoded=encoded, embedding=parts['embedding'], ids=ids, timing=dict(encoding_seconds=encoding - start, execution_seconds=execution - encoding, measurement_seconds=measurement - execution, reference_seconds=references - measurement, verifier_seconds=verification - references, total_model_seconds=verification - start))
