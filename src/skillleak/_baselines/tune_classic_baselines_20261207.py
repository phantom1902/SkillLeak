"""Finite fold-local baseline tuning. Only selected models read outer test rows."""
from pathlib import Path
import argparse
import csv
import json
import os
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '2')

import joblib
import numpy as np
from skillleak import trial_ledger as oa
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

import agentprint_skill_baseline as ap
from classic_fingerprint_models import DF, VarCNN
from baseline_tuning_inputs_20261207 import merge_time_bins, choose_validation, prepare


def softmax(x):
    x = x - x.max(1, keepdims=True)
    value = np.exp(x)
    return value / value.sum(1, keepdims=True)


def brief(metric):
    return {k: v for k, v in metric.items() if k != 'confusion'}


class Tuner:
    def __init__(self, config):
        self.cfg = config
        self.root, self.out = Path(config['output']), Path(config['small_output'])
        self.root.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.manifest, self.split = ap.read_json(config['manifest']), ap.read_json(config['folds'])
        self.labels = np.asarray([r['label'] for r in self.manifest['rows']])
        self.classes = np.asarray(sorted(self.manifest['known']))
        self.ids = np.asarray([r['id'] for r in self.manifest['rows']])
        self.agentcfg = ap.read_json(config['agentprint_config'])
        self.mtam = np.load(Path(self.agentcfg['output']) / 'mtam.npy', mmap_mode='r')
        with np.load(Path(config['original']) / 'inputs.npz') as archive:
            self.original = {k: archive[k] for k in archive.files}
        with np.load(self.root / 'uniform-inputs.npz') as archive:
            self.uniform = {k: archive[k] for k in archive.files}
        contract = dict(config=config, manifest_sha256=ap.sha(config['manifest']), folds_sha256=ap.sha(config['folds']),
                        code_sha256=ap.sha(__file__), input_sha256=ap.sha(self.root / 'uniform-inputs.npz'),
                        model_sha256=ap.sha(Path(__file__).with_name('classic_fingerprint_models.py')),
                        agentprint_model_sha256=ap.sha(Path(self.agentcfg['output']) / 'source/model.py'))
        if (self.root / 'contract.json').exists():
            assert ap.read_json(self.root / 'contract.json') == contract
        ap.save_json(self.root / 'contract.json', contract)
        joblib.dump(dict(manifest=self.manifest, classes=self.classes, config=config), self.root / 'inference-config.joblib')

    def status(self, **values):
        ap.save_json(self.root / 'status.json', values)

    def inputs(self, kind, trial, train):
        if kind == 'agentprint':
            x = self.mtam
            if trial == 'T2':
                x = merge_time_bins(x)
            return ap.transform_values(x, 'log1p'), np.zeros((len(x), 7), np.float32), None
        source = self.uniform if trial == 'T2' else self.original
        key = 'direction' if kind in ['df', 'varcnn-direction'] else 'directional_time' if kind == 'tiktok' else 'iat'
        scaler = StandardScaler().fit(self.original['metadata'][train])
        return source[key], scaler.transform(self.original['metadata']).astype(np.float32), scaler

    def new_model(self, kind, trial):
        if kind == 'agentprint':
            return ap.make_model(self.agentcfg, self.classes)
        net = VarCNN(len(self.classes)) if kind.startswith('varcnn') else DF(len(self.classes), tiktok=kind == 'tiktok')
        if trial != 'T0':
            method = 'varcnn' if kind.startswith('varcnn') else kind
            for layer in net.modules():
                if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    layer.momentum = self.cfg[method]['batchnorm_momentum']
        return net

    def old_checkpoint(self, kind, fold):
        if kind == 'agentprint':
            return Path(self.agentcfg['output']) / f'fold{fold}/log1p/best.pt'
        root = self.cfg['original_df'] if kind == 'df' else self.cfg['original']
        return Path(root) / kind / f'fold{fold}/best.pt'

    def evaluate(self, net, x, meta, indexes):
        net.eval()
        outputs = []
        with torch.inference_mode():
            for offset in range(0, len(indexes), 64):
                ii = indexes[offset:offset + 64]
                a = torch.as_tensor(x[ii], device='cuda')
                b = torch.as_tensor(meta[ii], device='cuda')
                z = net(a) if a.ndim == 4 else net(a, b)
                outputs.append(z.cpu().numpy())
        probability = softmax(np.concatenate(outputs))
        metric = ap.metrics(self.labels[indexes], self.classes[probability.argmax(1)], self.classes)
        return metric, probability

    def branch(self, method, kind, fold, trial):
        folder = self.root / method / f'fold{fold}' / trial / kind
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / 'validation.json'
        if target.exists():
            return ap.read_json(target)
        train, validation, _ = ap.role_indices(self.manifest, self.split, fold)
        x, meta, scaler = self.inputs(kind, trial, train)
        ap.setup_torch(self.cfg['seed'])
        net = self.new_model(kind, trial).cuda()
        checkpoint = self.old_checkpoint(kind, fold) if trial == 'T0' else folder / 'best.pt'
        if trial == 'T0':
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            net.load_state_dict(saved['model'])
            epoch = int(saved['epoch'])
        else:
            epoch = self.fit(net, x, meta, train, validation, method, kind, fold, trial, folder)
            net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model'])
        metric, scores = self.evaluate(net, x, meta, validation)
        np.savez_compressed(folder / 'validation.npz', ids=self.ids[validation], scores=scores)
        result = dict(status='complete', id=trial, method=method, kind=kind, fold=fold, best_epoch=epoch,
                      validation=brief(metric), checkpoint=str(checkpoint), checkpoint_sha256=ap.sha(checkpoint),
                      validation_ids=self.ids[validation].tolist(), training_ids=self.ids[train].tolist())
        ap.save_json(target, result)
        joblib.dump(scaler, folder / 'metadata-scaler.joblib')
        del net
        torch.cuda.empty_cache()
        return result

    def fit(self, net, x, meta, train, validation, method, kind, fold, trial, folder):
        settings = dict(self.cfg['training'])
        settings.update({k: v for k, v in self.cfg[method].items() if k in settings})
        hyper = self.cfg[method]
        opt_class = torch.optim.AdamW if hyper['optimizer'] == 'AdamW' else torch.optim.Adamax
        optimizer = opt_class(net.parameters(), lr=hyper['learning_rate'], weight_decay=hyper['weight_decay'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.3,
                                                               patience=settings['lr_patience'], min_lr=1e-6)
        gen = torch.Generator().manual_seed(self.cfg['seed'])
        first, best, best_epoch = 0, -1., -1
        last = folder / 'last.pt'
        if last.exists():
            saved = torch.load(last, map_location='cpu', weights_only=False)
            net.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.cuda()
            scheduler.load_state_dict(saved['scheduler'])
            first, best, best_epoch = saved['epoch'] + 1, saved['best'], saved['best_epoch']
            torch.set_rng_state(saved['rng'])
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
            gen.set_state(saved['generator'])
            history = folder / 'metrics.jsonl'
            if history.exists():
                records = [json.loads(line) for line in history.read_text().splitlines()]
                if any(r['epoch'] >= first for r in records):
                    history.rename(folder / f'metrics-before-resume-{time.time_ns()}.jsonl')
                    history.write_text(''.join(json.dumps(r)+'\n' for r in records if r['epoch'] < first))
        xtrain = torch.as_tensor(x[train], device='cuda')
        mtrain = torch.as_tensor(meta[train], device='cuda')
        target = torch.as_tensor(np.searchsorted(self.classes, self.labels[train]), device='cuda')
        amp = settings['bf16_training'] and torch.cuda.is_bf16_supported()
        batch = settings['batch_size']
        for epoch in range(first, settings['maximum_epochs']):
            if epoch >= settings['minimum_epochs'] and epoch - 1 - best_epoch >= settings['patience']:
                break
            start = time.monotonic()
            net.train()
            order = torch.randperm(len(train), generator=gen).numpy()
            batches = [order[i:i + batch] for i in range(0, len(order), batch)]
            if len(batches[-1]) == 1:
                batches[-2] = np.concatenate([batches[-2], batches.pop()])
            total, correct = 0., 0
            for indexes in batches:
                ii = torch.as_tensor(indexes, device='cuda')
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    logits = net(xtrain[ii]) if kind == 'agentprint' else net(xtrain[ii], mtrain[ii])
                    loss = nn.functional.cross_entropy(logits, target[ii], label_smoothing=settings['label_smoothing'])
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), settings['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * len(ii)
                correct += int((logits.argmax(1) == target[ii]).sum())
            valid, _ = self.evaluate(net, x, meta, validation)
            if valid['macro_f1'] > best:
                best, best_epoch = valid['macro_f1'], epoch
                ap.torch_save(folder / 'best.pt', dict(model=net.state_dict(), epoch=epoch, validation=brief(valid),
                              train_indices=train, validation_indices=validation, method=method, kind=kind, trial=trial,
                              contract_sha256=ap.sha(self.root / 'contract.json')))
            scheduler.step(valid['macro_f1'])
            row = dict(method=method, kind=kind, fold=fold, trial=trial, epoch=epoch,
                       train_accuracy=correct/len(train), train_loss=total/len(train),
                       val_accuracy=valid['accuracy'], val_macro_f1=valid['macro_f1'], best_epoch=best_epoch,
                       learning_rate=optimizer.param_groups[0]['lr'], bf16=amp, seconds=time.monotonic()-start)
            ap.torch_save(last, dict(model=net.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                          epoch=epoch, best=best, best_epoch=best_epoch, rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all(), generator=gen.get_state()))
            with (folder / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')
            self.status(stage='training', **row)
            if epoch % 10 == 0:
                print(json.dumps(row), flush=True)
        del xtrain, mtrain, target, optimizer
        return best_epoch

    def record(self, method, fold, trial, callback):
        folder = Path(self.cfg['study_directory']) / method / f'fold{fold}'
        folder.mkdir(parents=True, exist_ok=True)
        params = dict(method=method, fold=fold, candidate=trial,
                      config_sha256=ap.signature(self.cfg))
        ap.save_json(folder / (trial+'-request.json'), dict(params=params, output=str(self.root/method/f'fold{fold}'/trial)))
        study = oa.create_study(direction='maximize', storage=folder/'study.json', seed=self.cfg['seed'])
        completed = [t for t in study.trials if t.params == params and t.value is not None]
        handle = None if completed else study.ask(params)
        try:
            result = callback()
        except BaseException:
            if handle is not None:
                study.tell(handle, state='failed')
            raise
        if handle is not None:
            study.tell(handle, result['validation']['macro_f1'])
        else:
            assert completed[-1].value == result['validation']['macro_f1']
        return result

    def neural_candidate(self, method, fold, trial):
        path = self.root / method / f'fold{fold}' / trial / 'candidate.json'
        if path.exists():
            return ap.read_json(path)
        kinds = ['varcnn-direction', 'varcnn-time'] if method == 'varcnn' else [method]
        branches = [self.branch(method, kind, fold, trial) for kind in kinds]
        _, validation, _ = ap.role_indices(self.manifest, self.split, fold)
        values = []
        for branch in branches:
            with np.load(self.root/method/f'fold{fold}'/trial/branch['kind']/'validation.npz') as archive:
                np.testing.assert_array_equal(archive['ids'], self.ids[validation])
                values.append(archive['scores'])
        scores = np.mean(values, axis=0)
        metric = ap.metrics(self.labels[validation], self.classes[scores.argmax(1)], self.classes)
        result = dict(id=trial, validation=brief(metric), branches=branches)
        ap.save_json(path, result)
        return result

    def tree_candidate(self, fold, trial):
        folder = self.root/'kfp'/f'fold{fold}'/trial
        folder.mkdir(parents=True, exist_ok=True)
        if (folder/'candidate.json').exists():
            return ap.read_json(folder/'candidate.json')
        train, validation, _ = ap.role_indices(self.manifest, self.split, fold)
        if trial == 'T0':
            checkpoint = Path(self.cfg['original'])/'kfp'/f'fold{fold}'/'model.joblib'
            model = joblib.load(checkpoint)
        else:
            settings = next(r for r in self.cfg['kfp_trials'] if r['id'] == trial)
            model = RandomForestClassifier(**{k:v for k,v in settings.items() if k != 'id'}, n_jobs=3, random_state=self.cfg['seed'])
            model.fit(self.original['kfp'][train], self.labels[train])
            checkpoint = folder/'model.joblib'
            joblib.dump(model, checkpoint, compress=3)
        np.testing.assert_array_equal(model.classes_, self.classes)
        model.n_jobs = 1  # Deterministic floating-point reduction during verification.
        scores = model.predict_proba(self.original['kfp'][validation])
        result = dict(id=trial, validation=brief(ap.metrics(self.labels[validation], self.classes[scores.argmax(1)], self.classes)),
                      checkpoint=str(checkpoint), checkpoint_sha256=ap.sha(checkpoint))
        ap.save_json(folder/'candidate.json', result)
        return result

    def selected_test(self, method, fold, candidates):
        folder = self.root/method/f'fold{fold}'
        if (folder/'complete.json').exists():
            return ap.read_json(folder/'complete.json')
        chosen = choose_validation(candidates)
        selection = dict(method=method, fold=fold, selected=chosen['id'], criterion=self.cfg['selection'],
                         selected_validation=chosen['validation'], candidates=candidates, test_used_for_selection=False)
        ap.save_json(folder/'selection.json', selection)
        train, _, test = ap.role_indices(self.manifest, self.split, fold)
        def infer():
            if method == 'kfp':
                net = joblib.load(chosen['checkpoint'])
                assert ap.sha(chosen['checkpoint']) == chosen['checkpoint_sha256']
                net.n_jobs = 1
                return net.predict_proba(self.original['kfp'][test])
            scores = []
            for branch in chosen['branches']:
                assert ap.sha(branch['checkpoint']) == branch['checkpoint_sha256']
                net = self.new_model(branch['kind'], chosen['id']).cuda()
                net.load_state_dict(torch.load(branch['checkpoint'], map_location='cpu', weights_only=False)['model'])
                x, meta, _ = self.inputs(branch['kind'], chosen['id'], train)
                scores.append(self.evaluate(net, x, meta, test)[1])
                del net
                torch.cuda.empty_cache()
            return np.mean(scores, axis=0)
        scores = infer()
        replay = infer()
        np.testing.assert_array_equal(scores, replay)
        pred = self.classes[scores.argmax(1)]
        np.savez_compressed(folder/'predictions.npz', ids=self.ids[test], indices=test, labels=self.labels[test],
                            candidates=self.classes, scores=scores, predictions=pred)
        result = dict(status='complete', method=method, fold=fold, selected=chosen['id'],
                      metric=brief(ap.metrics(self.labels[test], pred, self.classes)), reload_exact=True)
        ap.save_json(folder/'complete.json', result)
        print('SELECTED_TEST '+json.dumps(result), flush=True)
        return result

    def run_method(self, method):
        for fold in range(5):
            candidates = []
            for trial in ['T0', 'T1', 'T2']:
                callback = (lambda f=fold,t=trial: self.tree_candidate(f,t)) if method == 'kfp' else (lambda f=fold,t=trial: self.neural_candidate(method,f,t))
                candidate = self.record(method, fold, trial, callback)
                candidates.append(candidate)
            self.selected_test(method, fold, candidates)
        rows = []
        selections = []
        for fold in range(5):
            folder = self.root/method/f'fold{fold}'
            with np.load(folder/'predictions.npz') as archive:
                rows.append({k:archive[k] for k in ['ids','indices','labels','scores','predictions']})
            selections.append(ap.read_json(folder/'selection.json'))
        indices = np.concatenate([r['indices'] for r in rows])
        order = np.argsort(indices)
        expected = np.flatnonzero(np.isin(self.labels, self.classes))
        np.testing.assert_array_equal(indices[order], expected)
        combined = {k:np.concatenate([r[k] for r in rows])[order] for k in rows[0]}
        metric = ap.metrics(combined['labels'], combined['predictions'], self.classes)
        out = self.out/method
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out/'out-of-fold.npz', **combined, candidates=self.classes)
        ap.save_json(out/'result.json', dict(status='complete', method=method, metric=metric, selections=selections,
                     query_logs_read=False, test_based_configuration_choice=False, new_online_calls=0))
        print('METHOD_COMPLETE '+json.dumps(dict(method=method, **brief(metric))), flush=True)
