"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np

def validate_inputs(inputs):
    if any((k in inputs for k in ['label', 'labels', 'seen', 'is_seen'])):
        raise ValueError('Query labels and seen flags are forbidden')
    if np.asarray(inputs['data'].get('native_mask', False)).any():
        raise ValueError('Query native logs are forbidden')
    if any((k.startswith('teacher') and np.isfinite(np.asarray(v, dtype=float)).any() for k, v in inputs['reply'].items())):
        raise ValueError('Query log teachers are forbidden')
