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
from paper_v12_runtime import FingerprintRuntime as SequenceRuntime, anonymous_data
from paper_v6_runtime import validate_inputs
from paper_v9_event_sequence import Residual, apply_residual
from paper_v8_enrollment_encoder import encode
from paper_v3_runtime import reference_scores
from paper_v4_canonical_measurement import canonical_infer
from paper_v4_reliability import predict_gate
from pooled_skill_model import standardized_scores as Z
from run_interaction_joint_classifier import NAMES, predict as head_predict
from run_paper_v9_event_sequence import coordinates, features, WEIGHTS
from run_interaction_multivector import tokens
from improve_skill_sequence_verifier import Verifier, score_arrays

class FingerprintRuntime(SequenceRuntime):

    def __init__(self, config_path):
        super().__init__(config_path)
        config = json.loads(Path(config_path).read_text('utf8'))
        current = joblib.load(config['current_verifier'])
        training = joblib.load(config['current_verifier_tokens'])
        expected = [self.model.bank['rows'][int(i)]['id'] for i in self.model.bank['train_indices']]
        if training['train_ids'] != expected or set(current['train_ids']) != set(expected):
            raise ValueError('Current matcher training role differs from configured bank')
        net = Verifier(normalized=True).cuda()
        net.load_state_dict(current['state'])
        self.model.verifier = net.eval()
        self.model.arrays = training['current']
        self.model.labels, self.model.groups = (training['labels'], training['groups'])

    def score_features(self, inputs):
        validate_inputs(inputs)
        raw = anonymous_data(inputs)
        start = time.perf_counter()
        m = self.model
        encoded = encode_queries(m.bank, inputs['data'], inputs['event_hist'])
        parts = score_encoded(m.bank, encoded, use_flow_support=False)
        hv = np.stack([np.stack([q['vectors'][n] for n in NAMES], 1) for q in encoded['members']], 1)
        old_execution = parts['execution'] + 0.2 * (Z(head_predict(self.native_head, hv)) - parts['head'])
        members, vectors, local = ([], [], [])
        for j, member in enumerate(m.bank['members']):
            ix = np.arange(len(inputs['ids']))
            net, _, ctx, view = member_inputs(member['artifact'], member['context_artifact'], raw, ix)
            base = coordinates(view, 'flow')
            decoder = self.decoders[j]
            residual = Residual(decoder['input_width'], decoder['output_width'], 'sequence')
            residual.load_state_dict(decoder['state'])
            prediction = apply_residual(residual, features(raw['flow_x'], base, member['artifact']), base, raw['flow_mask'])
            branches = dict(net.branches, context=ctx)
            v, t, score = ({}, {}, 0)
            for k, name in enumerate(NAMES):
                branch = copy.deepcopy(branches[name])
                branch.load_state_dict(self.branch_states[j][name])
                x = prediction[:, :, decoder['fields'][k]]
                q = encode(branch, x, raw['flow_mask'])
                v[name] = q
                t[name] = tokens(branch, x, raw['flow_mask'], ix, list(range(x.shape[-1])))
                score += WEIGHTS[k] * Z(retrieval(q, *gallery_groups(self.native_vectors[j][name], m.bank['rows'], m.bank['gallery_indices'])))
            score[:, np.asarray(member['known'])] -= 0.5
            members.append(score)
            vectors.append(np.stack([v[n] for n in NAMES], 1))
            local.append(t)
        E = Z(old_execution + 0.32 * (np.mean(members, 0) - parts['four']))
        L = canonical_infer(m.ma, m.measure, m.banks, inputs)
        R = reference_scores(m.artifacts['reference_uncertainty'], m.banks, m.catalog, m.artifacts['reply_semantics'], inputs)
        current_encoded = dict(encoded, members=[dict(q, local=t) for q, t in zip(encoded['members'], local)])
        with redirect_stdout(io.StringIO()):
            V = score_arrays(m.params, m.verifier, m.bank, m.arrays, m.labels, m.groups, current_encoded, 0.6 * E + 0.4 * L)
        evidence = np.stack((E, L, R, V), 2)
        scores = predict_gate(self.gate, evidence)[0]
        embedding = archived_embedding(np.stack(vectors, 1), encoded['relation_views'])
        if not np.isfinite(scores).all() or not np.isfinite(embedding).all():
            raise ValueError('Nonfinite fingerprint inference')
        return dict(scores=scores, embedding=embedding, candidate_names=self.names, evidence_features=evidence, seconds=time.perf_counter() - start)
