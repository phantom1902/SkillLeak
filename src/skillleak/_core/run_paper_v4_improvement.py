"""Final SkillLeak method component; historical experiment entry points omitted."""
from __future__ import annotations
import _release_paths
import joblib
import numpy as np
from paper_v3_grouped_train import make_query_inputs
from paper_v3_support_control import native_continuation
from pooled_skill_model import standardized_scores as Z
from run_interaction_joint_classifier import fit, NAMES
from improve_skill_sequence_verifier import score_arrays

def bundle(root):
    return dict(main_bank=root / 'execution/main-bank.joblib', task_measurement=root / 'physical/task/task-measurement.joblib', reference_uncertainty=root / 'reference/read-uncertainty.joblib', reference_catalog=root / 'reference/catalog.joblib', reply_semantics=root / 'reference/semantics/phase-model.joblib', verifier=root / 'verifier/joint/verifier.joblib', physical_bank=root / 'physical/precise/physical-bank.joblib', causal_bank=root / 'physical/causal/measurement.joblib', causal_args_bank=root / 'physical/causal-args/measurement.joblib')

def native_head(bank, folder):
    final = folder / 'native-head-final.joblib'
    if final.exists():
        return joblib.load(final)
    native = np.stack([np.stack([m['vectors'][n]['native'] for n in NAMES], 1) for m in bank['members']], 1)
    flow = np.stack([np.stack([m['vectors'][n]['flow'] for n in NAMES], 1) for m in bank['members']], 1)
    init = folder / 'native-initial'
    init.mkdir(exist_ok=True)
    artifact = joblib.load(init / 'model.joblib') if (init / 'model.joblib').exists() else fit(flow, native, bank['rows'], bank['train_indices'], bank['gallery_indices'], bank['candidates'], init, use_known_flow=False)
    head = native_continuation(artifact, native, bank['rows'], bank['gallery_indices'], bank['candidates'])
    if head['flow_ids'] or head['continued_flow_ids']:
        raise ValueError('Native head unexpectedly includes flow supervision')
    joblib.dump(head, final)
    return head

def parent_score(model, encoded, execution, loading, reference):
    base = 0.6 * Z(execution) + 0.4 * loading
    model.verifier.disable_joint = True
    try:
        delta = score_arrays(model.params, model.verifier, model.bank, model.arrays, model.labels, model.groups, encoded, base)
    finally:
        model.verifier.disable_joint = False
    return (base + 0.15 * reference + 0.2 * delta, np.stack((Z(execution), loading, reference, delta), axis=2))

def role_inputs(manifest, data, reply, owners, hist, event_hist, index):
    minimal = make_query_inputs(manifest, data, reply, owners, hist, index)
    return dict(minimal, data={k: minimal[k] for k in ('flow_x', 'flow_mask', 'native_x', 'native_mask')}, event_hist=event_hist[index])
