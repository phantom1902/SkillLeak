"""Final SkillLeak method component; historical experiment entry points omitted."""
from __future__ import annotations
import _release_paths
import numpy as np
from scipy.sparse import csr_matrix

def interpolation(length_width, knots):
    knots = np.asarray(knots, dtype=float)
    if len(knots) < 2 or np.any(np.diff(knots) <= 0) or knots[0] != 0 or (knots[-1] != length_width - 1):
        raise ValueError('Interpolation support must cover all legal record lengths')
    value = np.arange(length_width)
    right = np.clip(np.searchsorted(knots, value, side='right'), 1, len(knots) - 1)
    left = right - 1
    alpha = (value - knots[left]) / (knots[right] - knots[left])
    return csr_matrix((np.r_[1 - alpha, alpha], (np.r_[value, value], np.r_[left, right])), shape=(length_width, len(knots)))
