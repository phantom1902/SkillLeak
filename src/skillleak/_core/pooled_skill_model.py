"""Final SkillLeak method component; historical experiment entry points omitted."""
from __future__ import annotations
import _release_paths
import numpy as np

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def sampling_weights(labels, groups):
    values = np.zeros(len(labels), float)
    for label in np.unique(labels):
        families = np.unique(groups[labels == label])
        for group in families:
            mask = (labels == label) & (groups == group)
            values[mask] = 1 / (mask.sum() * len(families) * len(np.unique(labels)))
    return values / values.sum()

def standardized_scores(value):
    return np.clip((value - value.mean(1, keepdims=True)) / np.maximum(value.std(1, keepdims=True), 1e-06), -8, 8)
