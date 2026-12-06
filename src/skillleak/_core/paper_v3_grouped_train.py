"""Final SkillLeak method component; historical experiment entry points omitted."""
from __future__ import annotations
import _release_paths
from contextlib import contextmanager, ExitStack
import gc
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from unittest.mock import patch
import joblib
import numpy as np
from paper_v3_grouped_data import DEFAULT_HISTOGRAM, load_event_inputs, prepare_fold, read_json, save_json, sha
HISTORY = Path(_release_paths.resolve('skill-interaction-representation-20261201'))
NAMES = ['quantity', 'process', 'morphology', 'context']
SCORING = dict(weights=dict(quantity=0.24, process=0.24, morphology=0.12, context=0.4), alpha=1.0, bias=0.5)

def indices(manifest):
    rows = manifest['rows']
    roles = np.asarray([r['split'] for r in rows])
    labels = np.asarray([r['label'] for r in rows])
    known = np.asarray(manifest['known'])
    gallery = np.flatnonzero(roles == 'train')
    train = np.flatnonzero((roles == 'train') & np.isin(labels, known))
    return (train, gallery, known)

def frozen_recipe(root, manifest):
    path = root / 'frozen-training-recipe.json'
    if path.exists():
        recipe = read_json(path)
        if recipe['known'] != manifest['known'] or recipe['outer_fold'] != manifest['outer_fold']:
            raise ValueError('Recipe belongs to another fold/class partition')
        return recipe
    members = read_json(_release_paths.REPO_ROOT / 'configs/member-budgets.json')['members']
    coverage = CounterClasses(members)
    if set(coverage) != set(manifest['known']) or any((value != 2 for value in coverage.values())):
        raise ValueError('Each known class must occur in two committee members')
    recipe = dict(version=1, protocol='P1', outer_fold=manifest['outer_fold'], known=manifest['known'], unseen=manifest['unseen'], members=members, event_predictor_steps=1000, observation_predictor_steps=600, crossfit_event_steps=1000, crossfit_parts=3, relation_steps=1800, histogram_residual_steps=1200, initial_head_steps=800, conditional_head_steps=800, seed=42, channel_weights=SCORING['weights'], model_selection_on_outer_test=False, fitted_historical_parameters_reused=False)
    save_json(path, recipe)
    return recipe

def CounterClasses(members):
    from collections import Counter
    return Counter((c for member in members for c in member['known']))

def status(root, stage, **kwargs):
    save_json(root / 'training-progress.json', dict(stage=stage, pid=os.getpid(), timestamp=time.time(), **kwargs))

def model_stage(folder, train, rows, known, stage, sources, fit, dependencies=()):
    """Resume only complete models with identical source, IDs and ancestors."""
    folder.mkdir(parents=True, exist_ok=True)
    contract = dict(stage=stage, train_ids=[rows[i]['id'] for i in train], known=np.asarray(known).tolist(), adapter_sha256=sha(__file__), sources={str(Path(p).name): sha(p) for p in sources}, ancestors={str(Path(p)): sha(p) for p in dependencies})
    receipt = folder / 'stage-complete.json'
    output = folder / 'model.joblib'
    if receipt.exists():
        saved = read_json(receipt)
        if saved['inputs'] != contract or saved['model_sha256'] != sha(output):
            raise ValueError(f'Changed completed stage {stage}; preserve output and use a new attempt')
        artifact = joblib.load(output)
    else:
        inputs = folder / 'stage-inputs.json'
        if inputs.exists() and read_json(inputs) != contract:
            raise ValueError(f'Changed unfinished stage {stage}; use a new attempt')
        save_json(inputs, contract)
        started = time.perf_counter()
        restored_final = output.exists()
        artifact = joblib.load(output) if restored_final else fit()
        if set(artifact['train_ids']) != set(contract['train_ids']):
            raise ValueError(f'Fitted IDs differ from fold training IDs: {stage}')
        np.testing.assert_array_equal(artifact['known'], known)
        save_json(receipt, dict(inputs=contract, model_sha256=sha(output), status='complete', wall_seconds=time.perf_counter() - started, restored_final=restored_final))
    if set(artifact['train_ids']) != set(contract['train_ids']):
        raise ValueError(f'Restored IDs differ from fold training IDs: {stage}')
    np.testing.assert_array_equal(artifact['known'], known)
    return artifact

def fit_members(root, manifest, data, recipe, selected_member=None):
    import interaction_shared_attributes as common
    import interaction_observation_calibration as observation
    import interaction_crossfit_observation as crossfit
    import interaction_context_channel as context
    from unittest.mock import patch
    rows = manifest['rows']
    _, gallery, _ = indices(manifest)
    labels = np.asarray([r['label'] for r in rows])
    roles = np.asarray([r['split'] for r in rows])
    query = np.array([], dtype=int)
    for member in recipe['members']:
        k = member['member']
        if selected_member is not None and selected_member != k:
            continue
        keep = np.asarray(member['known'])
        train = np.flatnonzero((roles == 'train') & np.isin(labels, keep))
        if not np.all(data['native_mask'][train].any(1)) or not np.any(data['pairs'][train] >= 0):
            raise ValueError('Fold native inputs/pairs incomplete')
        base = root / f'members/member{k}'
        status(root, 'members', member=k, substage='semantic')
        a = model_stage(base / 'semantic', train, rows, keep, f'member{k}-semantic', [common.__file__], lambda: common.fit(data, rows, train, query, gallery, keep, base / 'semantic', steps=member['semantic_steps'], fixed_step=True), [root / 'event-inputs.joblib', root / 'frozen-training-recipe.json'])
        status(root, 'members', member=k, substage='observation')
        with patch.object(observation, 'evaluate', side_effect=AssertionError('P1 fixed budgets prohibit query checkpoint selection')):
            a = model_stage(base / 'observation', train, rows, keep, f'member{k}-observation', [observation.__file__], lambda: observation.fit(a, data, rows, train, query, gallery, base / 'observation', steps=member['observation_steps'], fixed_step=True), [base / 'semantic/model.joblib'])
            status(root, 'members', member=k, substage='crossfit')
            a = model_stage(base / 'crossfit', train, rows, keep, f'member{k}-crossfit', [crossfit.__file__], lambda: crossfit.fit(a, data, rows, train, query, gallery, base / 'crossfit', SCORING, steps=member['crossfit_steps'], fixed_step=True), [base / 'observation/model.joblib'])
        status(root, 'members', member=k, substage='context')
        c = model_stage(base / 'context', train, rows, keep, f'member{k}-context', [context.__file__], lambda: context.fit(data, rows, train, query, gallery, keep, base / 'context', steps=member['context_steps'], fixed_step=True), [root / 'event-inputs.joblib', root / 'frozen-training-recipe.json'])
        del a, c
        release_cuda()
        print('P1 MEMBER COMPLETE', manifest['outer_fold'], k, flush=True)

def release_cuda():
    import torch
    gc.collect()
    torch.cuda.empty_cache()

def member_views(root, manifest, data, flow_indices):
    from run_interaction_crosschannel_nested import prepare
    views = []
    for k in range(3):
        view, artifact = prepare(root / f'members/member{k}', data, flow_indices)
        expected = {r['id'] for r in manifest['rows'] if r['split'] == 'train' and r['label'] in artifact['known']}
        if set(artifact['train_ids']) != expected:
            raise ValueError('Member contains out-of-fold training tasks')
        views.append(view)
    return views

def histogram_input(rows):
    from scipy.sparse import load_npz
    histogram = load_npz(DEFAULT_HISTOGRAM)
    if histogram.shape != (len(rows) * 128, 640):
        raise ValueError('Unexpected deterministic event histogram layout')
    return np.sqrt(histogram.toarray()).reshape(len(rows), 128, 640).astype(np.float32)

def fit_relations(root, manifest, data, recipe):
    import run_interaction_allknown_coexecution as relation
    import run_interaction_coexecution_observation as residual
    train, _, known = indices(manifest)
    rows = manifest['rows']
    status(root, 'relation', substage='encoding_train_views')
    views = member_views(root, manifest, data, train)
    dependencies = [root / f'members/member{k}/{stage}/model.joblib' for k in range(3) for stage in ('crossfit', 'context')]
    status(root, 'relation', substage='coexecution1800')
    teacher = model_stage(root / 'relation', train, rows, known, 'allknown-relation', [relation.__file__], lambda: relation.fit(views, rows, train, known, root / 'relation', False, steps=recipe['relation_steps'], use_flow=True, channel_dropout=False), dependencies)
    status(root, 'relation', substage='histogram_residual1200')
    histogram = histogram_input(rows)
    artifact = model_stage(root / 'refinement', train, rows, known, 'histogram-refinement', [residual.__file__], lambda: residual.fit(views, teacher, data, rows, train, known, root / 'refinement', histogram), dependencies + [root / 'relation/model.joblib', DEFAULT_HISTOGRAM])
    if artifact['extra_width'] != 640:
        raise ValueError('Current M requires the 640-coordinate histogram residual')
    release_cuda()

def fit_initial_readout(root, manifest, data):
    import run_interaction_joint_classifier as joint
    rows = manifest['rows']
    train, gallery, _ = indices(manifest)
    candidates = np.arange(len(manifest['names']))
    folder = root / 'readout'
    folder.mkdir(exist_ok=True)
    members = []
    for k in range(3):
        status(root, 'initial_readout', substage='vectors', member=k)
        members.append(joint.member_vectors(root / f'members/member{k}', data, rows, train, gallery, folder / f'member{k}-vectors.joblib'))
    flow = np.stack([v['flow'] for v in members], axis=1)
    native = np.stack([v['native'] for v in members], axis=1)
    sources = [root / f'members/member{k}/{stage}/model.joblib' for k in range(3) for stage in ('crossfit', 'context')]
    target = folder / 'initial'
    target.mkdir(exist_ok=True)
    contract = dict(stage='initial-joint-readout', source_sha256=sha(joint.__file__), adapter_sha256=sha(__file__), ancestors={str(p): sha(p) for p in sources}, train_ids=[rows[i]['id'] for i in train], enrollment_ids=[rows[i]['id'] for i in gallery], candidates=candidates.tolist(), seed=42, steps=800)
    receipt = target / 'stage-complete.json'
    path = target / 'model.joblib'
    if receipt.exists():
        old = read_json(receipt)
        if old['inputs'] != contract or old['model_sha256'] != sha(path):
            raise ValueError('Changed completed initial readout')
        artifact = joblib.load(path)
    else:
        if (target / 'stage-inputs.json').exists() and read_json(target / 'stage-inputs.json') != contract:
            raise ValueError('Changed unfinished initial readout')
        save_json(target / 'stage-inputs.json', contract)
        status(root, 'initial_readout', substage='fit800')
        started = time.perf_counter()
        restored_final = path.exists()
        artifact = joblib.load(path) if restored_final else joint.fit(flow, native, rows, train, gallery, candidates, target, seed=42)
        if set(artifact['flow_ids']) != set(contract['train_ids']) or set(artifact['enrollment_ids']) != set(contract['enrollment_ids']):
            raise ValueError('Initial readout fitted on disallowed tasks')
        save_json(receipt, dict(inputs=contract, model_sha256=sha(path), status='complete', wall_seconds=time.perf_counter() - started, restored_final=restored_final))
    release_cuda()
    return artifact

class ModuleProxy:

    def __init__(self, original, **overrides):
        self.original = original
        self.overrides = overrides

    def __getattr__(self, name):
        return self.overrides[name] if name in self.overrides else getattr(self.original, name)

def canonical(path):
    return str(Path(path)).replace('\\', '/').casefold()

@contextmanager
def redirected_training(module, root, aligned, banks=None, causal=None, exact=None, extra=None):
    """Restrict legacy fit() file reads to explicitly supplied new-fold inputs.

    A module-local proxy is used, not a global joblib monkeypatch. An unknown
    historical load fails rather than silently importing a historical weight.
    """
    out = root / 'adapter-layout'
    frozen = root / 'adapter-frozen'
    mapping = {canonical(_release_paths.resolve('skill-balanced-20261130/aligned-inputs.joblib')): aligned}
    if banks is not None:
        mapping[canonical(frozen / 'main/physical-bank.joblib')] = banks[0]
        if len(banks) > 1:
            mapping[canonical(out / 'causal-replay-01/measurement.joblib')] = banks[1]
            mapping[canonical(out / 'causal-replay-01/byte-model.joblib')] = banks[1]['byte']
        if len(banks) > 2:
            mapping[canonical(out / 'causal-replay-args-01/measurement.joblib')] = banks[2]
    if causal is not None:
        mapping[canonical(out / 'causal-replay-01/measurement.joblib')] = causal
        mapping[canonical(out / 'causal-replay-01/byte-model.joblib')] = causal['byte']
    for key, value in (extra or {}).items():
        mapping[canonical(key)] = value

    def load(path, *args, **kwargs):
        key = canonical(path)
        if key not in mapping:
            raise ValueError(f'Unapproved legacy model/input read in P1 {module.__name__}: {path}')
        return mapping[key]

    def np_load(path, *args, **kwargs):
        if canonical(path) == canonical(_release_paths.resolve('skill-balanced-20261130/correct-replay-targets.npz')) and exact is not None:
            return dict(teacher=exact)
        raise ValueError(f'Unapproved legacy numpy input read in P1: {path}')
    with ExitStack() as stack:
        stack.enter_context(patch.object(module, 'joblib', ModuleProxy(joblib, load=load)))
        if hasattr(module, 'OUT'):
            stack.enter_context(patch.object(module, 'OUT', out))
        if hasattr(module, 'FROZEN'):
            stack.enter_context(patch.object(module, 'FROZEN', frozen))
        if exact is not None:
            stack.enter_context(patch.object(module, 'np', ModuleProxy(np, load=np_load)))
        yield

def artifact_stage(root, manifest, name, filename, ids, source_modules, fit, dependencies=()):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    receipt = folder / (filename + '.complete.json')
    contract = dict(stage=name, fitting_ids=[manifest['rows'][i]['id'] for i in ids], adapter_sha256=sha(__file__), input_sha256=sha(root / 'preparation-complete.json'), sources={Path(p).name: sha(p) for p in source_modules}, ancestors={str(p): sha(p) for p in dependencies})
    if receipt.exists():
        old = read_json(receipt)
        if old['inputs'] != contract or old['sha256'] != sha(path):
            raise ValueError(f'Completed P1 artifact changed: {name}/{filename}')
        return joblib.load(path)
    inputs = folder / (filename + '.inputs.json')
    if inputs.exists() and read_json(inputs) != contract:
        raise ValueError(f'Unfinished P1 artifact has changed inputs: {name}/{filename}')
    save_json(inputs, contract)
    status(root, name, artifact=filename)
    started = time.perf_counter()
    restored_final = path.exists()
    artifact = joblib.load(path) if restored_final else fit(folder, path)
    if not isinstance(artifact, dict):
        raise ValueError('A fitted artifact must be a provenance-bearing dictionary')
    artifact = dict(artifact, p1_fitting_ids=contract['fitting_ids'], p1_protocol=manifest.get('protocol', 'P1'), outer_fold=manifest['outer_fold'], historical_parameters_reused=False)
    joblib.dump(artifact, path)
    save_json(receipt, dict(inputs=contract, sha256=sha(path), status='complete', wall_seconds=time.perf_counter() - started, restored_final=restored_final))
    release_cuda()
    return artifact

def fit_physical(root, manifest):
    import balanced_skill_bytes as byte
    import improve_skill_causal_replay as causal
    import improve_skill_measurement_uncertainty as uncertainty
    import improve_skill_task_measurement as task
    from scipy.stats import t
    from improve_skill_observation_evidence import source_modes
    aligned = joblib.load(root / 'aligned-inputs.joblib')
    m, _, reply, owners, hist = aligned
    if [r['id'] for r in m['rows']] != [r['id'] for r in manifest['rows']]:
        raise ValueError('Fold event and response task orders differ')
    train, _, _ = indices(manifest)
    labels = np.asarray([r['label'] for r in manifest['rows']])
    lengths = np.load(_release_paths.resolve('skill-pooled-20261130/static-candidates.npz'))['lengths']
    exact = np.load(root / 'correct-replay-targets.npz')['teacher']
    initial = artifact_stage(root, manifest, 'physical/precise', 'byte-model.joblib', train, [byte.__file__], lambda folder, path: byte.fit(reply, hist, owners, train, path, seed=42, steps=1000))
    if not np.array_equal(initial['train_indices'], train):
        raise ValueError('Precise replay decoder fitted a different flow role')
    prediction = byte.predict(initial, reply, hist)
    phase = artifact_stage(root, manifest, 'physical/precise', 'phase-model.joblib', train, [byte.__file__], lambda folder, path: byte.fit_phase(reply, owners, prediction, train, seed=42, steps=700), [root / 'physical/precise/byte-model.joblib'])
    loading = np.isin(owners, train) & (reply['teacher'][:, 2] == 1)
    error = reply['response_growth'][loading] - prediction[loading, 0] - lengths[labels[owners[loading]]]
    df, loc, scale = t.fit(error)
    bias = float(np.median(error))
    sigma = max(float(np.median(abs(error - bias))) * 1.4826, 20.0)
    bank = dict(byte=initial, phase=phase, lengths=lengths, candidates=np.arange(len(lengths)), calibration=dict(bias=bias, sigma=sigma), student=dict(df=df, loc=loc, scale=scale), fork=source_modes(manifest['names']), train_ids=[manifest['rows'][i]['id'] for i in train], query_logs_read=False)
    joblib.dump(bank, root / 'physical/precise/physical-bank.joblib')
    banks = [bank]
    for use_args, name in [(False, 'causal'), (True, 'causal-args')]:

        def fit_causal(folder, path, use_args=use_args):
            args = SimpleNamespace(skill_args=use_args, steps=1500 if use_args else 1200)
            with redirected_training(causal, root, aligned, banks=banks, exact=exact):
                return causal.fit(args, folder)
        child = artifact_stage(root, manifest, f'physical/{name}', 'measurement.joblib', train, [causal.__file__], fit_causal, [root / ('physical/causal/measurement.joblib' if use_args else 'physical/precise/physical-bank.joblib'), root / 'correct-replay-targets.npz'])
        banks.append(child)

    def fit_uncertainty(folder, path):
        args = SimpleNamespace(seed=42, steps=1200, offset_bound=0.0)
        with redirected_training(uncertainty, root, aligned, banks=banks):
            artifact, _ = uncertainty.fit(args, folder)
        return artifact
    un = artifact_stage(root, manifest, 'physical/uncertainty', 'uncertainty.joblib', train, [uncertainty.__file__], fit_uncertainty, [root / f'physical/{name}/{file}' for name, file in [('precise', 'physical-bank.joblib'), ('causal', 'measurement.joblib'), ('causal-args', 'measurement.joblib')]])

    def fit_task(folder, path):
        args = SimpleNamespace(seed=43, steps=1600, class_weight=0.25, phase_weight=0.05)
        with redirected_training(task, root, aligned):
            artifact, _ = task.fit(args, folder, un, banks)
        return artifact
    task_ids = np.asarray([i for i in train if not un['fork'][manifest['rows'][i]['label']]])
    tm = artifact_stage(root, manifest, 'physical/task', 'task-measurement.joblib', task_ids, [task.__file__], fit_task, [root / 'physical/uncertainty/uncertainty.joblib'])
    joblib.dump(dict(banks=banks, task=tm, uncertainty=un), root / 'physical/physical-bundle.joblib')
    return (banks, tm)

def physical_scores(root, manifest):
    import torch
    import balanced_skill_bytes as byte
    import improve_skill_task_measurement as task
    from paper_validation_physical import aggregate
    bundle = joblib.load(root / 'physical/physical-bundle.joblib')
    _, _, reply, owners, hist = joblib.load(root / 'aligned-inputs.joblib')
    initial = bundle['banks'][0]
    prediction = byte.predict(initial['byte'], reply, hist)
    phase = byte.phase_predict(initial['phase'], reply, owners, prediction)
    mixture = aggregate(initial, reply, owners, prediction, phase)['mixture']
    artifact = bundle['task']
    net = task.TaskMeasurement(artifact['width'], artifact['event_width'], artifact['initial']['state']).cuda()
    net.load_state_dict(artifact['state'])
    inputs = dict(ids=[r['id'] for r in manifest['rows']], reply=reply, owners=owners, hist=hist)
    actual = task.infer(artifact, net, bundle['banks'], inputs)
    return (mixture, actual)

def fit_conditional_readout(root, manifest):
    import run_interaction_length_conditioned_head as conditioned
    train, gallery, _ = indices(manifest)
    rows = manifest['rows']
    initial = joblib.load(root / 'readout/initial/model.joblib')
    vectors = [joblib.load(root / f'readout/member{k}-vectors.joblib') for k in range(3)]
    flow = np.stack([v['flow'] for v in vectors], axis=1)
    native = np.stack([v['native'] for v in vectors], axis=1)
    mixture, _ = physical_scores(root, manifest)

    def fit(folder, path):
        with patch.object(conditioned, 'TRAIN_STEPS', 800), patch.object(conditioned, 'TRAIN_SEED', 42):
            return conditioned.fit(initial, flow, native, train, gallery, rows, np.arange(len(manifest['names'])), mixture[train], path)
    return artifact_stage(root, manifest, 'readout/final', 'model.joblib', train, [conditioned.__file__], fit, [root / 'readout/initial/model.joblib', root / 'physical/physical-bundle.joblib'])

def register_read_catalog(root, manifest):
    from collections import defaultdict
    from prepare_correct_replay_targets import sessions
    anchors, allgroups, paths = (defaultdict(set) for _ in range(3))
    for row in manifest['rows']:
        if row['split'] != 'train':
            continue
        allgroups[row['label']].add(row['group'])
        source = root / 'native-inputs' / (row['id'] + '.jsonl')
        for context in sessions(source).values():
            for blocks in context['messages'].values():
                returned = []
                tools = [b for b in blocks.values() if b.get('type') == 'tool_use']
                only_package = bool(tools)
                for block in tools:
                    path = block.get('input', {}).get('file_path', '')
                    prefix = f"/skills/{row['skill']}/"
                    result = context['results'].get(block.get('id'))
                    allowed = block.get('name') == 'Read' and prefix in path and (Path(path).name.lower() != 'skill.md') and result and (not result.get('is_error'))
                    if not allowed:
                        only_package = False
                        continue
                    size = len(json.dumps(result.get('content'), ensure_ascii=False).encode('utf8'))
                    relative = path.split(prefix, 1)[1]
                    key = (row['label'], relative, int(size))
                    anchors[key].add(row['group'])
                    paths[key].add(str(source))
                    returned.append((relative, size))
                if only_package and len(returned) > 1:
                    key = (row['label'], ' + '.join(sorted((p for p, _ in returned))), sum((size for _, size in returned)))
                    anchors[key].add(row['group'])
                    paths[key].add(str(source))
    records = [dict(label=c, path=p, size=size, groups=sorted(gs), frequency=(len(gs) + 0.5) / (len(allgroups[c]) + 1), source_logs=sorted(paths[c, p, size])) for (c, p, size), gs in sorted(anchors.items())]
    catalog = dict(records=records, names=manifest['names'], enrollment_only=True, query_logs_read=False, enrollment_ids=[r['id'] for r in manifest['rows'] if r['split'] == 'train'])
    folder = root / 'reference'
    folder.mkdir(exist_ok=True)
    joblib.dump(catalog, folder / 'catalog.joblib')
    return catalog

def fit_reference(root, manifest):
    import improve_skill_reply_semantics as semantics
    import improve_skill_reference_evidence as reference
    aligned = joblib.load(root / 'aligned-inputs.joblib')
    train, gallery, _ = indices(manifest)
    banks = joblib.load(root / 'physical/physical-bundle.joblib')['banks']

    def fit_semantic(folder, path):
        with redirected_training(semantics, root, aligned, banks=banks):
            artifact, _ = semantics.fit(SimpleNamespace(steps=2400), folder)
        return artifact
    artifact_stage(root, manifest, 'reference/semantics', 'phase-model.joblib', train, [semantics.__file__], fit_semantic, [root / 'physical/causal/measurement.joblib'])

    def fit_read(folder, path):
        with redirected_training(reference, root, aligned, banks=banks):
            artifact, _ = reference.fit(SimpleNamespace(seed=42, steps=1200), folder)
        return artifact
    artifact_stage(root, manifest, 'reference', 'read-uncertainty.joblib', train, [reference.__file__], fit_read, [root / 'physical/physical-bundle.joblib'])
    register_read_catalog(root, manifest)

def export_execution_bank(root, manifest, data):
    """Same inference-bank schema as P0, populated solely by new P1 fits."""
    from paper_validation_main import member_inputs, member_vectors, member_tokens
    from run_interaction_coexecution_observation import corrected_view, teacher_model
    from run_interaction_crosschannel import encode as encode_relation
    rows = {i: {key: row[key] for key in ('id', 'label', 'group', 'split')} for i, row in enumerate(manifest['rows']) if row['split'] == 'train'}
    train, gallery, known = indices(manifest)
    compact = {key: data[key][gallery] for key in ('flow_x', 'flow_mask', 'native_x', 'native_mask', 'pairs')}
    native_pos = np.arange(len(gallery))
    train_pos = np.searchsorted(gallery, train)
    paths = dict(relation=root / 'relation/model.joblib', refinement=root / 'refinement/model.joblib', head=root / 'readout/final/model.joblib', inputs=root / 'event-inputs.joblib', histograms=DEFAULT_HISTOGRAM)
    folder = root / 'execution'
    folder.mkdir(exist_ok=True)
    path = folder / 'main-bank.joblib'
    for k in range(3):
        paths[f'member{k}'] = root / f'members/member{k}/crossfit/model.joblib'
        paths[f'context{k}'] = root / f'members/member{k}/context/model.joblib'
    sources = {key: dict(path=str(p), sha256=sha(p)) for key, p in paths.items()}
    if path.exists():
        bank = joblib.load(path)
        if bank['sources'] != sources:
            raise ValueError('Existing execution bank has different fitted ancestors')
        return bank
    relation_artifact, refinement, head = (joblib.load(paths[key]) for key in ('relation', 'refinement', 'head'))
    allowed_ids = {manifest['rows'][i]['id'] for i in train}
    for artifact in (relation_artifact, refinement):
        if set(artifact['train_ids']) != allowed_ids:
            raise ValueError('Relation fitted IDs differ from this fold')
    if set(head['continued_flow_ids']) != allowed_ids or set(head['continued_native_ids']) != {row['id'] for row in rows.values()}:
        raise ValueError('Readout fitted IDs differ from this fold')
    histogram = histogram_input(manifest['rows'])[gallery]
    relation = teacher_model(relation_artifact, refinement['widths'])
    members, relation_views = ([], [])
    for k in range(3):
        status(root, 'execution_bank', member=k)
        artifact, ctx_artifact = (joblib.load(paths[f'member{k}']), joblib.load(paths[f'context{k}']))
        member_known = artifact['known']
        support = np.asarray([i for i in train if rows[i]['label'] in member_known])
        support_pos = np.searchsorted(gallery, support)
        net, values, ctx, view = member_inputs(artifact, ctx_artifact, compact, train_pos)
        flow = member_vectors(net, values, ctx, view, train_pos, 'flow')
        native = member_vectors(net, values, ctx, view, native_pos, 'native')
        native_tokens = member_tokens(net, ctx, view, native_pos, 'native')
        flow_tokens = member_tokens(net, ctx, view, support_pos, 'flow')
        members.append(dict(artifact=artifact, context_artifact=ctx_artifact, known=member_known, vectors={n: dict(flow=flow[n], native=native[n]) for n in NAMES}, local={n: dict(flow=flow_tokens[n][0], flow_mask=flow_tokens[n][1], native=native_tokens[n][0], native_mask=native_tokens[n][1]) for n in NAMES}, flow_indices=train, native_indices=gallery, support_indices=support))
        corrected = corrected_view(refinement, view, compact, train_pos, histogram)
        relation_views.append(dict(flow=encode_relation(relation, corrected, train_pos, 'flow'), native=encode_relation(relation, view, native_pos, 'native')))
    bank = dict(version=2, protocol='P1', outer_fold=manifest['outer_fold'], rows=rows, known=known, candidates=np.arange(len(manifest['names'])), gallery_indices=gallery, train_indices=train, members=members, relation_artifact=relation_artifact, refinement_artifact=refinement, head_artifact=head, relation_views=relation_views, omitted_relation_views={}, sources=sources)
    joblib.dump(bank, path)
    release_cuda()
    return bank

def fold_train_tokens(bank, raw):
    """Complete committee-held known-class tokens; all IDs remain outer-train."""
    from paper_validation_main import member_inputs, member_tokens
    train = bank['train_indices']
    n = len(train)
    data = dict(flow_x=raw['flow_x'][train], flow_mask=raw['flow_mask'][train], native_x=np.zeros((n, 128, 45), np.float32), native_mask=np.zeros((n, 128), bool))
    result = []
    for member in bank['members']:
        support = np.searchsorted(train, member['support_indices'])
        held = np.setdiff1d(np.arange(n), support)
        net, values, ctx, view = member_inputs(member['artifact'], member['context_artifact'], data, held)
        extra = member_tokens(net, ctx, view, held, 'flow')
        local = {}
        for name in NAMES:
            token = np.zeros((n, 32, 32), np.float32)
            mask = np.zeros((n, 32), bool)
            token[support] = member['local'][name]['flow']
            mask[support] = member['local'][name]['flow_mask']
            token[held], mask[held] = extra[name]
            if not np.isfinite(token).all() or not mask.any(1).all():
                raise ValueError('Invalid outer-train verifier tokens')
            local[name] = (token, mask)
        result.append(local)
    return result

def verifier_arrays(bank, data):
    import improve_skill_sequence_verifier as verifier
    complete = fold_train_tokens(bank, data)
    with patch.object(verifier, 'all_train_tokens', lambda ignored: complete):
        return verifier.bank_arrays(bank, include_pseudounseen=True)

def fit_verifiers(root, manifest, data):
    import improve_skill_sequence_verifier as verifier
    import improve_skill_joint_reference_verifier as joint
    bank = export_execution_bank(root, manifest, data)
    train = bank['train_indices']
    basic, _, _ = verifier.bank_arrays(bank, include_pseudounseen=False)
    args = SimpleNamespace(seed=42, steps=1400, normalized=False, warm_start=False, include_pseudounseen=False, shortlist=5, exemplars=3)

    def fit_base(folder, path):
        artifact, _ = verifier.fit(args, folder, basic)
        return artifact
    initial = artifact_stage(root, manifest, 'verifier/base', 'verifier.joblib', train, [verifier.__file__], fit_base, [root / 'execution/main-bank.joblib'])
    del basic
    arrays, labels, groups = verifier_arrays(bank, data)

    def fit_normalized(folder, path):
        args = SimpleNamespace(seed=42, steps=1400, normalized=True, warm_start=True, include_pseudounseen=True, shortlist=5, exemplars=3)
        previous = root / 'adapter-layout/sequence-verifier-01/verifier.joblib'
        with redirected_training(verifier, root, None, extra={previous: initial}):
            artifact, _ = verifier.fit(args, folder, arrays)
        return artifact
    parent = artifact_stage(root, manifest, 'verifier/normalized', 'verifier.joblib', train, [verifier.__file__], fit_normalized, [root / 'execution/main-bank.joblib', root / 'verifier/base/verifier.joblib'])

    def fit_joint(folder, path):
        args = SimpleNamespace(seed=42, steps=1600, shortlist=5, exemplars=3)
        previous = root / 'adapter-layout/sequence-verifier-pseudounseen-attempt2/verifier.joblib'
        physical = joblib.load(root / 'physical/physical-bundle.joblib')['banks']
        with redirected_training(joint, root, None, banks=physical, extra={previous: parent}):
            joint.fit(args, arrays, labels, folder)
        return joblib.load(path)
    artifact_stage(root, manifest, 'verifier/joint', 'verifier.joblib', train, [joint.__file__], fit_joint, [root / 'execution/main-bank.joblib', root / 'verifier/normalized/verifier.joblib'])
    release_cuda()

def make_query_inputs(manifest, data, reply, owners, hist, query):
    positions = np.flatnonzero(np.isin(owners, query))
    owner_mapping = {int(old): new for new, old in enumerate(query)}
    query_owners = np.asarray([owner_mapping[int(owners[i])] for i in positions])
    query_reply = {key: value[positions] for key, value in reply.items() if not key.startswith('teacher')}
    n = len(query)
    inputs = dict(ids=[manifest['rows'][i]['id'] for i in query], flow_x=data['flow_x'][query], flow_mask=data['flow_mask'][query], native_x=np.zeros((n, 128, 45), np.float32), native_mask=np.zeros((n, 128), bool), reply=query_reply, owners=query_owners, hist=hist[positions])
    return inputs

def result_metrics(scores, labels, known):
    from sklearn.metrics import confusion_matrix, f1_score
    prediction = scores.argmax(1)
    labels = np.asarray(labels)
    seen = np.isin(labels, known)
    per_class = {str(int(c)): dict(n=int((labels == c).sum()), correct=int(((labels == c) & (prediction == labels)).sum()), accuracy=float((prediction[labels == c] == c).mean())) for c in np.unique(labels)}
    groups = {}
    for name, mask in [('seen', seen), ('unseen', ~seen), ('overall', np.ones(len(labels), bool))]:
        group_labels = np.unique(labels[mask])
        groups[name] = dict(correct=int((prediction[mask] == labels[mask]).sum()), n=int(mask.sum()), accuracy=float((prediction[mask] == labels[mask]).mean()), mean_class_accuracy=float(np.mean([per_class[str(int(c))]['accuracy'] for c in group_labels])))
    s, u = (groups['seen']['accuracy'], groups['unseen']['accuracy'])
    a, b = (groups['seen']['mean_class_accuracy'], groups['unseen']['mean_class_accuracy'])
    groups.update(harmonic=float(2 * s * u / max(s + u, 1e-12)), harmonic_class=float(2 * a * b / max(a + b, 1e-12)), macro_f1=float(f1_score(labels, prediction, labels=np.arange(scores.shape[1]), average='macro', zero_division=0)), top3=float(np.mean(np.any(np.argsort(scores, axis=1)[:, -3:] == labels[:, None], axis=1))), confusion=confusion_matrix(labels, prediction, labels=np.arange(scores.shape[1])).tolist(), per_class=per_class)
    return groups

def score_outer_test(root, manifest, data):
    import torch
    import improve_skill_task_measurement as task
    import improve_skill_reference_evidence as reference
    import improve_skill_sequence_verifier as verifier
    from improve_skill_joint_reference_verifier import JointVerifier
    from paper_validation_main import encode_queries, score_encoded
    from pooled_skill_model import standardized_scores as Z
    bank = export_execution_bank(root, manifest, data)
    _, _, reply, owners, hist = joblib.load(root / 'aligned-inputs.joblib')
    query = np.flatnonzero(np.asarray([r['split'] == 'test' for r in manifest['rows']]))
    inp = make_query_inputs(manifest, data, reply, owners, hist, query)
    encoded = encode_queries(bank, inp, histogram_input(manifest['rows'])[query])
    parts = score_encoded(bank, encoded)
    bundle = joblib.load(root / 'physical/physical-bundle.joblib')
    tm = bundle['task']
    net = task.TaskMeasurement(tm['width'], tm['event_width'], tm['initial']['state']).cuda()
    net.load_state_dict(tm['state'])
    measurement = task.infer(tm, net, bundle['banks'], inp)
    baseline = 0.6 * Z(parts['execution']) + 0.4 * measurement
    read = joblib.load(root / 'reference/read-uncertainty.joblib')
    catalog = joblib.load(root / 'reference/catalog.joblib')
    semantic = joblib.load(root / 'reference/semantics/phase-model.joblib')
    semantic_path = root / 'adapter-layout/reply-semantics-01/phase-model.joblib'
    with redirected_training(reference, root, None, extra={semantic_path: semantic}):
        read_scores = reference.score(read, bundle['banks'], catalog, inp, 0.5)
    arrays, labels, groups = verifier_arrays(bank, data)
    joint = joblib.load(root / 'verifier/joint/verifier.joblib')
    net = JointVerifier().cuda()
    net.load_state_dict(joint['state'])
    args = SimpleNamespace(shortlist=5, exemplars=3)
    delta = verifier.score_arrays(args, net, bank, arrays, labels, groups, encoded, baseline)
    scores = baseline + 0.15 * read_scores + 0.2 * delta
    folder = root / 'test'
    folder.mkdir(exist_ok=True)
    output = folder / 'predictions.npz'
    np.savez_compressed(output, ids=np.asarray(inp['ids']), indices=query, scores=scores, prediction=scores.argmax(1), execution=parts['execution'], measurement=measurement, reference=read_scores, verifier=delta, embedding=parts['embedding'])
    truth = np.asarray([manifest['rows'][i]['label'] for i in query])
    result = dict(protocol='P1', outer_fold=manifest['outer_fold'], status='complete', metrics=result_metrics(scores, truth, bank['known']), predictions_sha256=sha(output), weights=dict(execution=0.6, measurement=0.4, reference=0.15, verifier=0.2), candidate_count=len(bank['candidates']), outer_query_logs_read=False, outer_query_flows_fitted=False, actual_unseen_flows_fitted=False, new_online_calls=0)
    save_json(folder / 'result.json', result)
    print('P1 OUTER FOLD COMPLETE', manifest['outer_fold'], {k: result['metrics'][k] for k in ('seen', 'unseen', 'overall', 'harmonic', 'macro_f1')}, flush=True)
    release_cuda()
    return result

def run(fold, output, stage, member=None):
    root = Path(output) / f'fold{fold}'
    if stage == 'prepare':
        return prepare_fold(fold, output)
    if shutil.disk_usage(root.anchor).free < 5 * 1024 ** 3:
        raise RuntimeError('Less than 5 GiB free on the experiment output volume')
    manifest, data = load_event_inputs(root)
    recipe = frozen_recipe(root, manifest)
    if stage in ('members', 'all-implemented'):
        fit_members(root, manifest, data, recipe, member)
    if stage in ('relations', 'all-implemented'):
        fit_relations(root, manifest, data, recipe)
    if stage in ('initial-readout', 'all-implemented'):
        fit_initial_readout(root, manifest, data)
    if stage in ('physical', 'all-implemented'):
        fit_physical(root, manifest)
    if stage in ('conditional-readout', 'all-implemented'):
        fit_conditional_readout(root, manifest)
    if stage in ('reference', 'all-implemented'):
        fit_reference(root, manifest)
    if stage in ('execution-bank', 'all-implemented'):
        export_execution_bank(root, manifest, data)
    if stage in ('verifiers', 'all-implemented'):
        fit_verifiers(root, manifest, data)
    if stage in ('score', 'all-implemented'):
        score_outer_test(root, manifest, data)
    required = ['members/member2/context/model.joblib', 'relation/model.joblib', 'refinement/model.joblib', 'readout/initial/model.joblib', 'physical/physical-bundle.joblib', 'readout/final/model.joblib', 'reference/catalog.joblib', 'reference/semantics/phase-model.joblib', 'reference/read-uncertainty.joblib', 'execution/main-bank.joblib', 'verifier/base/verifier.joblib', 'verifier/normalized/verifier.joblib', 'verifier/joint/verifier.joblib', 'test/result.json']
    remaining = [name for name in required if not (root / name).exists()]
    status(root, 'requested_stages_complete', completed_request=stage, full_model_complete=not remaining, remaining=remaining)
