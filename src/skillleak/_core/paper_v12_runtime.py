"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import copy
import io
import json
import time
from contextlib import redirect_stdout
from pathlib import Path
import joblib
import numpy as np
from balanced_skill_model import gallery_groups, retrieval
from paper_validation_main import encode_queries, score_encoded, member_inputs, archived_embedding
from paper_v5_runtime import FingerprintRuntime as ParentRuntime
from paper_v6_runtime import validate_inputs
from paper_v9_event_sequence import Residual, apply_residual
from paper_v8_enrollment_encoder import encode
from paper_v3_runtime import reference_scores
from paper_v4_canonical_measurement import canonical_infer
from paper_v4_reliability import predict_gate
from pooled_skill_model import standardized_scores as Z
from run_interaction_joint_classifier import NAMES, predict as head_predict
from run_paper_v9_event_sequence import coordinates, features, WEIGHTS
from improve_skill_sequence_verifier import score_arrays

def anonymous_data(inputs):
    validate_inputs(inputs)
    raw = inputs['data']
    n = len(raw['flow_x'])
    return dict(flow_x=raw['flow_x'], flow_mask=raw['flow_mask'], native_x=np.zeros((n, 128, 45), np.float32), native_mask=np.zeros((n, 128), bool))

class FingerprintRuntime(ParentRuntime):

    def __init__(self, config_path):
        super().__init__(config_path)
        config = json.loads(Path(config_path).read_text('utf8'))
        self.native_head = joblib.load(config['native_head'])
        self.decoders = [joblib.load(p) for p in config['decoder_paths']]
        self.branch_states = [{n: joblib.load(p)['state'] for n, p in paths.items()} for paths in config['enrollment_branch_paths']]
        self.native_vectors = []
        gallery = self.model.bank['gallery_indices']
        expected = [self.model.bank['rows'][int(i)]['id'] for i in gallery]
        train_ids = {self.model.bank['rows'][int(i)]['id'] for i in self.model.bank['train_indices']}
        for path, decoder in zip(config['gallery_vector_paths'], self.decoders):
            if set(decoder['flow_ids']) != train_ids:
                raise ValueError('Decoder training role differs from configured bank')
            with np.load(path) as cache:
                np.testing.assert_array_equal(cache['ids'], expected)
                self.native_vectors.append({n: cache['enrollment_' + n] for n in NAMES})

    def score_features(self, inputs):
        validate_inputs(inputs)
        data = anonymous_data(inputs)
        start = time.perf_counter()
        m = self.model
        encoded = encode_queries(m.bank, inputs['data'], inputs['event_hist'])
        parts = score_encoded(m.bank, encoded, use_flow_support=False)
        hv = np.stack([np.stack([q['vectors'][n] for n in NAMES], 1) for q in encoded['members']], 1)
        old_execution = parts['execution'] + 0.2 * (Z(head_predict(self.native_head, hv)) - parts['head'])
        member_scores, adapted_vectors = ([], [])
        for j, member in enumerate(m.bank['members']):
            indices = np.arange(len(inputs['ids']))
            net, _, ctx, view = member_inputs(member['artifact'], member['context_artifact'], data, indices)
            base = coordinates(view, 'flow')
            decoder = self.decoders[j]
            residual = Residual(decoder['input_width'], decoder['output_width'], 'sequence')
            residual.load_state_dict(decoder['state'])
            prediction = apply_residual(residual, features(inputs['data']['flow_x'], base, member['artifact']), base, inputs['data']['flow_mask'])
            branches = dict(net.branches, context=ctx)
            vectors = {}
            score = 0
            for k, n in enumerate(NAMES):
                branch = copy.deepcopy(branches[n])
                branch.load_state_dict(self.branch_states[j][n])
                q = encode(branch, prediction[:, :, decoder['fields'][k]], inputs['data']['flow_mask'])
                vectors[n] = q
                g = self.native_vectors[j][n]
                score = score + WEIGHTS[k] * Z(retrieval(q, *gallery_groups(g, m.bank['rows'], m.bank['gallery_indices'])))
            score[:, np.asarray(member['known'])] -= 0.5
            member_scores.append(score)
            adapted_vectors.append(np.stack([vectors[n] for n in NAMES], 1))
        execution = old_execution + 0.32 * (np.mean(member_scores, 0) - parts['four'])
        L = canonical_infer(m.ma, m.measure, m.banks, inputs)
        R = reference_scores(m.artifacts['reference_uncertainty'], m.banks, m.catalog, m.artifacts['reply_semantics'], inputs)
        output = {}
        for name, E in [('control', old_execution), ('matched_sequence', execution)]:
            baseline = 0.6 * Z(E) + 0.4 * L
            with redirect_stdout(io.StringIO()):
                V = score_arrays(m.params, m.verifier, m.bank, m.arrays, m.labels, m.groups, encoded, baseline)
            evidence = np.stack((Z(E), L, R, V), 2)
            output[name] = predict_gate(self.gate, evidence)[0]
        embedding = archived_embedding(np.stack(adapted_vectors, 1), encoded['relation_views'])
        if not np.isfinite(output['matched_sequence']).all() or not np.isfinite(embedding).all():
            raise ValueError('Nonfinite inference')
        return dict(scores=output['matched_sequence'], control_scores=output['control'], embedding=embedding, candidate_names=self.names, seconds=time.perf_counter() - start)
