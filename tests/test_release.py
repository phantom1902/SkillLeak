from pathlib import Path
import importlib, json
import numpy as np
import pytest
from skillleak.api import query_from_records, resolve_config, artifact_paths, training_lock
from skillleak.metrics import evaluate, from_confusion
ROOT = Path(__file__).resolve().parents[1]

def records(streams=2, turns=6):
    rows = []
    for stream in range(streams):
        for turn in range(turns):
            start = turn * 1.7 + stream * 0.23
            rows.extend([[start, 0, 400 + turn * 85, stream], [start + 0.02, 0, 30, stream], [start + 0.2, 1, 70 + turn * 3, stream], [start + 0.24, 1, 1200, stream], [start + 0.5, 1, 300, stream]])
    a = np.array(rows, float)
    return a[np.argsort(a[:, 0], kind='stable')]

def test_all_internal_modules_import_without_data_or_gpu():
    for p in (ROOT / 'src/skillleak/_core').glob('*.py'):
        if not p.stem.startswith('__'):
            importlib.import_module(p.stem)

@pytest.mark.parametrize('streams,turns', [(1, 6), (3, 9), (2, 72)])
def test_record_features_preserve_shapes_and_hide_query_logs(streams, turns):
    q = query_from_records(records(streams, turns))
    assert q['data']['flow_x'].shape == (1, 128, 115)
    assert q['event_hist'].shape == (1, 128, 640)
    assert np.isfinite(q['data']['flow_x']).all()
    assert not q['data']['native_x'].any() and (not q['data']['native_mask'].any())
    assert np.isnan(q['reply']['teacher']).all()
    assert np.isfinite(q['event_hist']).all()

def test_query_contract_rejects_truth_before_loading_a_model():
    from paper_v31_final_runtime import FingerprintRuntime
    runtime = object.__new__(FingerprintRuntime)
    with pytest.raises(ValueError, match='labels'):
        runtime.score_features({'labels': [1], 'data': {}, 'reply': {}})
    with pytest.raises(ValueError, match='native'):
        runtime.score_features({'data': {'native_mask': np.ones((1, 1), bool)}, 'reply': {}})
    with pytest.raises(ValueError, match='teachers'):
        runtime.score_features({'data': {}, 'reply': {'teacher': np.array([1.0])}})

def test_evaluation_ties_and_identity_alignment():
    x = np.array([[3.0, 3.0, 0.0], [0.0, 0.0, 2.0], [0.0, 2.0, 0.0]])
    result = evaluate(x, np.array([0, 2, 0]), [0, 1], ids=['a', 'b', 'c'])
    assert result['seen']['correct'] == 1 and result['seen']['n'] == 2
    assert result['unseen']['accuracy'] == 1
    with pytest.raises(ValueError, match='unique'):
        evaluate(x, np.array([0, 2, 0]), [0, 1], ids=['a', 'a', 'c'])

def test_portable_config_resolves_at_the_config_directory():
    config = resolve_config(ROOT / 'configs/fold0.json')
    assert list(artifact_paths(config))
    assert all((p.is_absolute() for p in artifact_paths(config)))

def test_lock_refuses_a_second_training_process(tmp_path):
    with training_lock(tmp_path):
        with pytest.raises(FileExistsError):
            with training_lock(tmp_path):
                pass
    assert not (tmp_path / 'training.lock').exists()

def test_enrollment_network_forward_and_backpropagation_cpu():
    import torch
    from balanced_skill_model import Branch
    torch.manual_seed(42)
    branch = Branch({'common': 6}, 45)
    x = torch.randn(4, 8, 6)
    mask = torch.ones(4, 8, dtype=torch.bool)
    z, logits, loss, _ = branch(x, mask, 'common')
    assert z.shape == (4, 128) and logits.shape == (4, 45)
    torch.testing.assert_close(z.norm(dim=1), torch.ones(4))
    (loss + logits.square().mean()).backward()
    assert all((torch.isfinite(p.grad).all() for p in branch.parameters() if p.grad is not None))

def test_sequence_residual_has_a_valid_cpu_optimizer_step(tmp_path):
    from paper_v9_event_sequence import fit
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 5, 8)).astype('float32')
    base = np.zeros((4, 5, 6), np.float32)
    native = rng.normal(size=base.shape).astype('float32')
    mask = np.ones((4, 5), bool)
    a, net = fit(x, base, native, mask, mask, np.tile(np.arange(5), (4, 1)), np.array([0, 0, 1, 1]), np.array(['a', 'b', 'c', 'd']), np.array([0, 1]), [[0, 1], [2, 3], [4, 5]], 'sequence', tmp_path, steps=2, device='cpu')
    assert a['steps'] == 2 and np.isfinite(a['curve'][-1]['loss'])
