"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import joblib
import interaction_shared_attributes as common
import interaction_observation_calibration as observation
import interaction_context_channel as context

def prepare(base, data, indices):
    a = joblib.load(base / 'crossfit/model.joblib')
    c = joblib.load(base / 'context/model.joblib')
    _, x = observation.restore(a, data, indices)
    result = {}
    for n, fields in common.FIELDS.items():
        cols = [common.ALL_FIELDS.index(i) for i in fields]
        result[n] = dict(flow=x['flow'][:, :, cols], native=x['native'][:, :, cols], flow_mask=x['flow_mask'], native_mask=x['native_mask'])
    result['context'] = context.representation(c['event'], data, indices)
    return (result, a)
