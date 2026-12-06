"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import time
import joblib
import numpy as np
from paper_v3_runtime import CurrentModel, reference_scores
from paper_validation_main import encode_queries, score_encoded
from paper_v4_canonical_measurement import canonical_infer
from paper_v4_reliability import predict_gate
from improve_skill_sequence_verifier import Verifier, score_arrays
from pooled_skill_model import standardized_scores as Z
from paper_validation_features import extract

class FingerprintRuntime:

    def __init__(self, config_path):
        config = json.loads(Path(config_path).read_text(encoding='utf8'))
        self.names = config['candidate_names']
        self.model = CurrentModel({key: Path(value) for key, value in config['model_paths'].items()})
        parent = Verifier(normalized=True).cuda()
        parent.load_state_dict({key: value for key, value in self.model.artifacts['verifier']['state'].items() if not key.startswith(('joint.', 'readout.'))})
        parent.eval()
        self.model.verifier = parent
        self.gate = joblib.load(config['query_gate']) if config.get('query_gate') else None
        if len(self.names) != len(self.model.candidates):
            raise ValueError('Candidate names do not match the bank')

    def score_features(self, inputs):
        if 'labels' in inputs or 'label' in inputs:
            raise ValueError('Query labels are forbidden')
        if np.asarray(inputs['data'].get('native_mask', False)).any():
            raise ValueError('Query native logs are forbidden')
        if any((key.startswith('teacher') and np.isfinite(np.asarray(value, dtype=float)).any() for key, value in inputs['reply'].items())):
            raise ValueError('Query log teachers are forbidden')
        m = self.model
        start = time.perf_counter()
        encoded = encode_queries(m.bank, inputs['data'], inputs['event_hist'])
        parts = score_encoded(m.bank, encoded)
        L = canonical_infer(m.ma, m.measure, m.banks, inputs)
        R = reference_scores(m.artifacts['reference_uncertainty'], m.banks, m.catalog, m.artifacts['reply_semantics'], inputs)
        base = 0.6 * Z(parts['execution']) + 0.4 * L
        with redirect_stdout(io.StringIO()):
            V = score_arrays(m.params, m.verifier, m.bank, m.arrays, m.labels, m.groups, encoded, base)
        x = np.stack((Z(parts['execution']), L, R, V), axis=2)
        parent = base + 0.15 * R + 0.2 * V
        scores = parent if self.gate is None else predict_gate(self.gate, x)[0]
        if not np.isfinite(scores).all() or not np.isfinite(parts['embedding']).all():
            raise ValueError('Nonfinite inference')
        return dict(scores=scores, parent_scores=parent, embedding=parts['embedding'], candidate_names=self.names, seconds=time.perf_counter() - start)

    def score_pcap(self, pcap):
        start = time.perf_counter()
        data, reply, hist, event_hist, info = extract(Path(pcap))
        inputs = dict(ids=np.array(['anonymous-query']), data=data, reply=reply, hist=hist, event_hist=event_hist, owners=np.zeros(len(reply['response_mass']), np.int64))
        result = self.score_features(inputs)
        result.update(total_seconds=time.perf_counter() - start, top3=[self.names[int(i)] for i in np.argsort(-result['scores'][0], kind='stable')[:3]])
        return result
