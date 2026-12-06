"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from pathlib import Path
import numpy as np
from run_interaction_joint_classifier import NAMES
ROOT = _release_paths.REPO_ROOT
V8 = Path(_release_paths.resolve('skill-paper-v8-20261203'))
WEIGHTS = (0.24, 0.24, 0.12, 0.4)

def coordinates(view, kind):
    return np.concatenate([view[n][kind] for n in NAMES], axis=-1)

def features(raw, base, artifact):
    scaler = artifact['event']['flow_scaler']
    return np.concatenate((np.clip((raw - scaler.mean_) / scaler.scale_, -8, 8).astype(np.float32), base), axis=-1)
