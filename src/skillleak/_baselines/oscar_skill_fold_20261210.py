"""Fold-generic copy of frozen Oscar runner; only fold and cardinality adapters changed."""
from pathlib import Path
import argparse
import json
import os
import random
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '2')

import numpy as np
import torch

import agentprint_skill_baseline as ap
from oscar_skill_core_20261209 import source_modules, prepare, augment_training, retrieve


def brief(value):
    return {k: v for k, v in value.items() if k != 'confusion'}


class OscarRun:
    def __init__(self, config):
        self.cfg = config
        assert config['fold'] in range(5) and config['other_folds_enabled']
        self.root = Path(config['output'])
        self.out = Path(config['small_output'])
        self.out.mkdir(parents=True, exist_ok=True)
        self.manifest, self.split = ap.read_json(config['manifest']), ap.read_json(config['folds'])
        self.train, self.validation, self.test = ap.role_indices(self.manifest, self.split, config['fold'])
        assert all(len(x) > 0 for x in [self.train, self.validation, self.test])
        assert set(self.labels_for(self.train)) == set(self.manifest['known'])
        self.ids = np.asarray([r['id'] for r in self.manifest['rows']])
        self.labels = np.asarray([r['label'] for r in self.manifest['rows']])
        self.classes = np.asarray(sorted(self.manifest['known']))
        assert len(self.classes) == 30
        with np.load(self.root / 'inputs.npz') as a:
            self.x = a['direction'].copy()
        assert self.x.shape == (len(self.ids), 10000) and np.isin(self.x, [-1, 0, 1]).all()
        self.contract = dict(config=config, runner_sha256=ap.sha(__file__),
                             core_sha256=ap.sha(Path(__file__).with_name('oscar_skill_core_20261209.py')),
                             packet_reader_sha256=ap.sha(Path(__file__).with_name('classic_fingerprint_suite.py')),
                             helpers_sha256=ap.sha(Path(ap.__file__)),
                             manifest_sha256=ap.sha(config['manifest']), folds_sha256=ap.sha(config['folds']),
                             inputs_sha256=ap.sha(self.root / 'inputs.npz'),
                             source_inspection_sha256=ap.sha(config['source_inspection']))
        contract = self.root / 'contract.json'
        if contract.exists():
            assert ap.read_json(contract) == self.contract, 'Contract changed; use a new attempt'
        else:
            ap.save_json(contract, self.contract)
        self.contract_sha = ap.sha(contract)
        ap.save_json(self.out / 'contract.json', self.contract)
        self.model_module, self.loss_module = source_modules(config)
        self.train_y = np.eye(30, dtype=np.int8)[np.searchsorted(self.classes, self.labels[self.train])]
        self.val_y = np.eye(30, dtype=np.int8)[np.searchsorted(self.classes, self.labels[self.validation])]

    def labels_for(self, indexes):
        return [self.manifest['rows'][int(i)]['label'] for i in indexes]

    def status(self, **value):
        ap.save_json(self.root / 'status.json', value)

    def augmentation(self):
        path = self.root / 'augmented-training.npz'
        marker = self.root / 'augmentation.json'
        if marker.exists():
            record = ap.read_json(marker)
            assert record['sha256'] == ap.sha(path)
            with np.load(path) as a:
                return a['direction'].copy(), a['labels'].copy()
        with np.load(self.root / 'inputs.npz') as a:
            stamp = a['timestamp'][self.train]
        x, y, provenance = augment_training(self.x[self.train], stamp, self.train_y, self.ids[self.train], self.cfg)
        n = len(self.train); expected = 2*n + self.cfg['augmentation']['mix_passes']*(n//2)
        assert x.shape == (expected, 10000) and y.shape == (expected, 30)
        allowed = set(self.ids[self.train])
        assert all(set(p['source_ids']) <= allowed for p in provenance)
        np.savez_compressed(path, direction=x, labels=y)
        record = dict(status='complete', count=len(x), source_task_count=len(allowed),
                      multilabel_rows=int((y.sum(1) > 1).sum()), provenance=provenance,
                      sha256=ap.sha(path), train_ids=self.ids[self.train].tolist())
        ap.save_json(marker, record)
        ap.save_json(self.out / 'augmentation.json', record)
        return x, y

    def model_and_loss(self):
        settings = self.cfg['training']
        model = self.model_module.DF(**self.cfg['network']).cuda()
        loss = self.loss_module.MultiLoss(30, self.cfg['network']['emb_size'],
                                         settings['threshold'], settings['beta'], settings['loss_type']).cuda()
        return model, loss

    def encode(self, model, x):
        model.eval()
        values = []
        with torch.inference_mode():
            for begin in range(0, len(x), 64):
                value = torch.from_numpy(x[begin:begin+64, None].astype(np.float32)).cuda()
                values.append(model(value).cpu().numpy())
        return np.concatenate(values)

    def train_model(self, x, y):
        complete = self.root / 'training-complete.json'
        if complete.exists():
            record = ap.read_json(complete)
            assert record['checkpoint_sha256'] == ap.sha(self.root / 'best.pt')
            return record
        settings = self.cfg['training']
        ap.setup_torch(self.cfg['seed'])
        model, criterion = self.model_and_loss()
        optimizer = torch.optim.SGD([
            dict(params=model.parameters(), lr=settings['learning_rate']),
            dict(params=criterion.parameters(), lr=settings['learning_rate'] * settings['proxy_learning_rate_multiplier'])
        ], weight_decay=settings['weight_decay'], momentum=settings['momentum'], nesterov=settings['nesterov'])
        generator = torch.Generator().manual_seed(self.cfg['seed'])
        first, best, best_epoch, updates = 0, float('inf'), -1, 0
        elapsed_before = 0.
        last = self.root / 'last.pt'
        if last.exists():
            saved = torch.load(last, map_location='cpu', weights_only=False)
            assert saved['contract_sha256'] == self.contract_sha
            model.load_state_dict(saved['model']); criterion.load_state_dict(saved['criterion'])
            optimizer.load_state_dict(saved['optimizer'])
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.cuda()
            first, best, best_epoch, updates = saved['epoch'] + 1, saved['best'], saved['best_epoch'], saved['updates']
            elapsed_before = saved['total_seconds']
            torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
            random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
            generator.set_state(saved['generator'])
            log = self.root / 'metrics.jsonl'
            records = [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
            if any(r['epoch'] >= first for r in records):
                log.rename(self.root / f'metrics-before-resume-{time.time_ns()}.jsonl')
                log.write_text(''.join(json.dumps(r)+'\n' for r in records if r['epoch'] < first), encoding='utf-8')
        xx = torch.from_numpy(x[:, None].astype(np.float32)).cuda()
        yy = torch.from_numpy(y).cuda()
        vx = torch.from_numpy(self.x[self.validation, None].astype(np.float32)).cuda()
        vy = torch.from_numpy(self.val_y).cuda()
        batch = settings['batch_size']; steps = len(x) // batch
        amp = settings['bf16_training'] and torch.cuda.is_bf16_supported()
        started = time.monotonic(); torch.cuda.reset_peak_memory_stats()
        for epoch in range(first, settings['epochs']):
            tick = time.monotonic(); model.train()
            order = torch.randperm(len(x), generator=generator)[:steps*batch]
            train_losses, proxy_losses, sample_losses = [], [], []
            for step in range(steps):
                index = order[step*batch:(step+1)*batch].cuda()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    embedding = model(xx[index])
                    loss = criterion(embedding, yy[index])
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    criterion.loss_type = 'proxy'
                    proxy = criterion(embedding, yy[index])
                    criterion.loss_type = settings['loss_type']
                loss.backward()
                torch.nn.utils.clip_grad_value_(model.parameters(), settings['gradient_value_clip'])
                torch.nn.utils.clip_grad_value_(criterion.parameters(), settings['gradient_value_clip'])
                optimizer.step(); updates += 1
                train_losses.append(float(loss.detach())); proxy_losses.append(float(proxy))
                sample_losses.append(float(loss.detach() - proxy))
            model.eval(); val_losses = []
            with torch.inference_mode():
                for begin in range(0, len(vx), batch):
                    loss = criterion(model(vx[begin:begin+batch]), vy[begin:begin+batch])
                    val_losses.append(float(loss))
            val_loss = float(np.mean(val_losses))
            if not np.isfinite(val_loss):
                raise RuntimeError('Nonfinite validation loss')
            if val_loss < best:
                best, best_epoch = val_loss, epoch
                ap.torch_save(self.root / 'best.pt', dict(model=model.state_dict(), criterion=criterion.state_dict(),
                              epoch=epoch, validation_loss=val_loss, contract_sha256=self.contract_sha,
                              train_ids=self.ids[self.train].tolist(), validation_ids=self.ids[self.validation].tolist()))
            total_seconds = elapsed_before + time.monotonic() - started
            ap.torch_save(last, dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                          epoch=epoch, updates=updates, best=best, best_epoch=best_epoch, total_seconds=total_seconds,
                          contract_sha256=self.contract_sha, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                          python_rng=random.getstate(), numpy_rng=np.random.get_state(), generator=generator.get_state()))
            row = dict(stage='training', fold=self.cfg['fold'], epoch=epoch, epochs=settings['epochs'], updates=updates,
                       train_loss=float(np.mean(train_losses)), train_proxy_loss=float(np.mean(proxy_losses)),
                       train_sample_loss=float(np.mean(sample_losses)), validation_loss=val_loss,
                       best_validation_loss=best, best_epoch=best_epoch, seconds=time.monotonic()-tick,
                       total_seconds=total_seconds, bf16=amp, peak_gpu_bytes=torch.cuda.max_memory_allocated())
            with (self.root / 'metrics.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row)+'\n')
            self.status(**row)
            if epoch % 10 == 0 or epoch + 1 == settings['epochs']:
                print(json.dumps(row), flush=True)
        record = dict(status='complete', epochs=settings['epochs'], updates=updates, best_epoch=best_epoch,
                      best_validation_loss=best, seconds=total_seconds, bf16=amp,
                      checkpoint_sha256=ap.sha(self.root / 'best.pt'), parameters=sum(p.numel() for p in model.parameters()))
        ap.save_json(complete, record)
        ap.save_json(self.out / 'training-complete.json', record)
        del model, criterion, optimizer, xx, yy, vx, vy
        torch.cuda.empty_cache()
        return record

    def load_best(self):
        model, loss = self.model_and_loss()
        saved = torch.load(self.root / 'best.pt', map_location='cpu', weights_only=False)
        assert saved['contract_sha256'] == self.contract_sha
        model.load_state_dict(saved['model']); loss.load_state_dict(saved['criterion'])
        return model.eval(), loss

    def metric(self, indexes, score):
        value = ap.metrics(self.labels[indexes], self.classes[score.argmax(1)], self.classes)
        ranked = np.argsort(-score, axis=1, kind='stable')[:, :5]
        value['top5'] = float((self.classes[ranked] == self.labels[indexes, None]).any(axis=1).mean())
        return value

    def evaluate(self, x, y, training):
        self.status(stage='building_bank', fold=self.cfg['fold'])
        model, criterion = self.load_best()
        tick = time.monotonic()
        bank = self.encode(model, x)
        bank_seconds = time.monotonic() - tick
        proxies = criterion.proxies.detach().cpu().numpy().copy()
        validation = self.encode(model, self.x[self.validation])
        candidates = []
        for k in self.cfg['retrieval']['k_candidates']:
            score, _, _ = retrieve(bank, y, proxies, validation, k)
            candidates.append(dict(k=k, validation=brief(self.metric(self.validation, score))))
        chosen = max(candidates, key=lambda r: r['validation']['macro_f1'])
        selection = dict(fold=self.cfg['fold'], selected=chosen, candidates=candidates, checkpoint_sha256=ap.sha(self.root / 'best.pt'),
                         checkpoint_selection='minimum validation original loss; earlier tie',
                         train_ids=self.ids[self.train].tolist(), validation_ids=self.ids[self.validation].tolist(),
                         test_used_for_selection=False, contract_sha256=self.contract_sha)
        ap.save_json(self.root / 'selection.json', selection)
        ap.save_json(self.out / 'selection.json', selection)
        np.savez_compressed(self.root / 'validation-embeddings.npz', embedding=validation,
                            ids=self.ids[self.validation], labels=self.labels[self.validation], candidates=self.classes)
        np.savez_compressed(self.root / 'fingerprint-bank.npz', embedding=bank, labels=y, proxies=proxies,
                            source_train_ids=self.ids[self.train], candidates=self.classes)
        self.status(stage='frozen_test_evaluation', fold=self.cfg['fold'], selected_k=chosen['k'])
        tick = time.monotonic()
        query = self.encode(model, self.x[self.test])
        encode_seconds = time.monotonic() - tick
        tick = time.monotonic()
        score, sample, proxy = retrieve(bank, y, proxies, query, chosen['k'])
        retrieval_seconds = time.monotonic() - tick
        del model, criterion
        torch.cuda.empty_cache()
        model, criterion = self.load_best()
        reloaded = self.encode(model, self.x[self.test])
        np.testing.assert_array_equal(query, reloaded)
        np.testing.assert_array_equal(proxies, criterion.proxies.detach().cpu().numpy())
        again, _, _ = retrieve(bank, y, proxies, reloaded, chosen['k'])
        np.testing.assert_array_equal(score, again)
        np.savez_compressed(self.root / 'predictions.npz', ids=self.ids[self.test], indices=self.test,
                            labels=self.labels[self.test], candidates=self.classes, embedding=query,
                            scores=score, sample_scores=sample, proxy_scores=proxy,
                            predictions=self.classes[score.argmax(1)])
        # Also measure train/validation geometry, without selecting anything on it.
        train_score, _, _ = retrieve(bank, y, proxies, bank[:len(self.train)], chosen['k'])
        val_score, _, _ = retrieve(bank, y, proxies, validation, chosen['k'])
        result = dict(status='complete', method='Oscar author DF and MultiLoss, single-Skill adaptation', fold=self.cfg['fold'],
                      test=self.metric(self.test, score), validation=brief(self.metric(self.validation, val_score)),
                      train_resubstitution=brief(self.metric(self.train, train_score)),
                      sample_only_diagnostic=brief(self.metric(self.test, sample)),
                      proxy_only_diagnostic=brief(self.metric(self.test, proxy)),
                      training=training, k=chosen['k'], bank_rows=len(bank), bank_dimension=512, proxy_rows=30,
                      bank_build_seconds=bank_seconds, query_encode_seconds=encode_seconds,
                      query_retrieval_seconds=retrieval_seconds, reload_exact=True,
                      predictions_sha256=ap.sha(self.root / 'predictions.npz'),
                      bank_sha256=ap.sha(self.root / 'fingerprint-bank.npz'),
                      validation_embeddings_sha256=ap.sha(self.root / 'validation-embeddings.npz'),
                      query_logs_read=False, new_online_calls=0, skillleak_retrained=False, other_folds_enabled=False,
                      input='10000 model-service IP/TCP packet directions, not Tor cells', contract_sha256=self.contract_sha)
        ap.save_json(self.root / 'result.json', result)
        ap.save_json(self.out / 'result.json', result)
        self.status(stage='complete', fold=self.cfg['fold'], test=brief(result['test']))
        print('OSCAR_COMPLETE '+json.dumps(brief(result['test'])), flush=True)

    def run(self):
        if (self.root / 'result.json').exists():
            print('Already complete; no training repeated', flush=True)
            return
        x, y = self.augmentation()
        with ap.gpu_lock(self.cfg['gpu_lock']):
            if torch.cuda.mem_get_info()[0] < 5*1024**3:
                raise RuntimeError('Less than 5GiB free GPU memory')
            training = self.train_model(x, y)
            self.evaluate(x, y, training)
