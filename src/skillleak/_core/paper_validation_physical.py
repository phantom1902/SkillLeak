"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from scipy.special import log_softmax, logsumexp
from scipy.stats import t
from pooled_skill_model import standardized_scores as Z

def aggregate(bank, reply, owners, prediction, phase, *, prior='learned'):
    """Keep raw Laplace for B1 and candidate-wise Z scores for M."""
    candidates = np.asarray(bank['candidates'])
    np.testing.assert_array_equal(candidates, np.arange(len(bank['lengths'])))
    residual = reply['response_growth'] - prediction[:, 0]
    cal, student = (bank['calibration'], bank['student'])
    lp = -abs(residual[:, None] - cal['bias'] - bank['lengths']) / cal['sigma']
    st = t.logpdf(residual[:, None] - bank['lengths'], student['df'], loc=student['loc'], scale=student['scale'])
    a, b = ([], [])
    owners = np.asarray(owners)
    unique = np.unique(owners)
    np.testing.assert_array_equal(unique, np.arange(len(unique)))
    for i in unique:
        ix = np.flatnonzero(owners == i)
        if prior == 'learned':
            weights = log_softmax(phase[ix])
        elif prior == 'uniform':
            weights = np.full(len(ix), -np.log(len(ix)))
        elif prior == 'hard':
            weights = np.full(len(ix), -np.inf)
            weights[np.argmax(phase[ix])] = 0.0
        else:
            raise ValueError('Unknown phase prior')
        a.append(logsumexp(lp[ix] + weights[:, None], axis=0))
        b.append(logsumexp(st[ix] + weights[:, None], axis=0))
    laplace, student_score = (np.stack(a), np.stack(b))
    return dict(laplace=laplace, student=student_score, mixture=0.5 * Z(laplace) + 0.5 * Z(student_score), candidates=candidates)
