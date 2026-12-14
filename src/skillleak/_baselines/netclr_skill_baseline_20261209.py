"""Fold-local author NetCLR pretraining, classification and explicit k-NN adaptation."""
from pathlib import Path
import argparse
import copy
import json
import math
import os
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','2')

import numpy as np
import torch
from torch import nn

import agentprint_skill_baseline as ap
from recent_bank_source_20261209 import load_netclr,make_augmentor,info_nce,bank_scores,verify_sources


def brief(metric):
    return {k:v for k,v in metric.items() if k!='confusion'}


class NetCLRRun:
    def __init__(self,config):
        self.cfg=config;self.settings=config['netclr']
        self.root=Path(config['output'])/'netclr';self.out=Path(config['small_output'])/'netclr'
        self.root.mkdir(parents=True,exist_ok=True);self.out.mkdir(parents=True,exist_ok=True)
        verify_sources(config)
        self.manifest,self.split=ap.read_json(config['manifest']),ap.read_json(config['folds'])
        self.ids=np.asarray([r['id'] for r in self.manifest['rows']])
        self.labels=np.asarray([r['label'] for r in self.manifest['rows']])
        self.classes=np.asarray(sorted(self.manifest['known']))
        with np.load(config['packet_inputs']) as a:self.x=a['direction'].copy()
        assert self.x.shape==(len(self.labels),5000) and np.isin(self.x,[-1,0,1]).all()
        self.contract=dict(config=config,runner_sha256=ap.sha(__file__),
                           shared_sha256=ap.sha(Path(__file__).with_name('recent_bank_source_20261209.py')),
                           manifest_sha256=ap.sha(config['manifest']),folds_sha256=ap.sha(config['folds']),
                           source_manifest_sha256=ap.sha(config['author_manifest']),input_sha256=ap.sha(config['packet_inputs']))
        if (self.root/'contract.json').exists():assert ap.read_json(self.root/'contract.json')==self.contract
        ap.save_json(self.root/'contract.json',self.contract)

    def status(self,**values):
        ap.save_json(self.root/'status.json',values)

    def log(self,folder,row):
        with (folder/'metrics.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        self.status(**row)

    def tidy_log(self,folder,first):
        p=folder/'metrics.jsonl'
        if p.exists():
            records=[json.loads(line) for line in p.read_text().splitlines()]
            if any(r['epoch']>=first for r in records):
                p.rename(folder/f'metrics-before-resume-{time.time_ns()}.jsonl')
                p.write_text(''.join(json.dumps(r)+'\n' for r in records if r['epoch']<first),encoding='utf-8')

    def pretrain(self,fold,train,namespace):
        folder=self.root/f'fold{fold}/pretrain';folder.mkdir(parents=True,exist_ok=True)
        final=folder/'final.pt'
        if (folder/'complete.json').exists():
            assert ap.read_json(folder/'complete.json')['checkpoint_sha256']==ap.sha(final)
            return final
        ap.setup_torch(self.cfg['seed'])
        model=namespace['DFsimCLR'](namespace['DFNet'](512),self.settings['embedding_dimension']).cuda()
        optimizer=torch.optim.Adam(model.parameters(),lr=self.settings['pretrain_learning_rate'])
        generator=torch.Generator().manual_seed(self.cfg['seed'])
        batch=self.settings['pretrain_batch_size'];epochs=self.settings['pretrain_epochs']
        steps_per_epoch=len(train)//batch
        if steps_per_epoch<1:raise ValueError('Insufficient training role for contrastive batch')
        first,updates=0,0
        last=folder/'last.pt'
        if last.exists():
            saved=torch.load(last,map_location='cpu',weights_only=False)
            assert saved['contract_sha256']==ap.sha(self.root/'contract.json')
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            for state in optimizer.state.values():
                for k,v in state.items():
                    if torch.is_tensor(v):state[k]=v.cuda()
            first,updates=saved['epoch']+1,saved['updates']
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
            random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng']);generator.set_state(saved['generator'])
            self.tidy_log(folder,first)
        augmentation=make_augmentor(namespace)
        input_train=self.x[train].astype(np.int64)
        amp=self.settings['bf16_training'] and torch.cuda.is_bf16_supported()
        started=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for epoch in range(first,epochs):
            tick=time.monotonic();model.train();loss_sum=0.
            order=torch.randperm(len(train),generator=generator).numpy()[:steps_per_epoch*batch]
            for step in range(steps_per_epoch):
                progress=max(0.,(epoch+step/steps_per_epoch-10)/max(1,epochs-10))
                lr=self.settings['pretrain_learning_rate']*.5*(1+math.cos(math.pi*progress))
                for group in optimizer.param_groups:group['lr']=lr
                indexes=order[step*batch:(step+1)*batch]
                views=np.stack([augmentation.augment(input_train[i]) for _ in range(2) for i in indexes]).astype(np.float32)
                data=torch.from_numpy(views[:,None]).cuda()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                    z=model(data)
                    loss=info_nce(z,self.settings['temperature'])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite pretrain loss')
                loss.backward();optimizer.step();loss_sum+=float(loss.detach());updates+=1
            row=dict(stage='pretraining',method='netclr',fold=fold,epoch=epoch,loss=loss_sum/steps_per_epoch,
                     updates=updates,learning_rate=lr,seconds=time.monotonic()-tick,bf16=amp,
                     peak_gpu_bytes=torch.cuda.max_memory_allocated())
            if (epoch+1)%10==0 or epoch+1==epochs:
                ap.torch_save(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,updates=updates,
                               contract_sha256=ap.sha(self.root/'contract.json'),torch_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),
                               python_rng=random.getstate(),generator=generator.get_state()))
            self.log(folder,row)
            if epoch%20==0:print(json.dumps(row),flush=True)
        ap.torch_save(final,dict(model=model.state_dict(),epochs=epochs,updates=updates,train_indices=train,
                       augmentation_fitted_ids=self.ids[train].tolist(),contract_sha256=ap.sha(self.root/'contract.json')))
        ap.save_json(folder/'complete.json',dict(status='complete',checkpoint_sha256=ap.sha(final),epochs=epochs,
                     updates=updates,seconds=time.monotonic()-started,pretrain_ids=self.ids[train].tolist(),
                     model_parameters=sum(p.numel() for p in model.parameters())))
        del model,optimizer;torch.cuda.empty_cache()
        return final

    def model(self,namespace,checkpoint=None,pretrained=False):
        net=namespace['DFNet'](len(self.classes))
        if checkpoint:
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)['model']
            if pretrained:
                state={k[len('backbone.'):]:v for k,v in state.items() if k.startswith('backbone.') and not k.startswith('backbone.fc')}
                result=net.load_state_dict(state,strict=False)
                assert set(result.missing_keys)=={'fc.weight','fc.bias'} and not result.unexpected_keys
            else:net.load_state_dict(state)
        return net.cuda()

    def evaluate(self,net,indexes,embedding=False):
        net.eval();outputs=[]
        old=net.fc
        if embedding:net.fc=nn.Identity()
        try:
            with torch.inference_mode():
                for begin in range(0,len(indexes),64):
                    ii=indexes[begin:begin+64]
                    data=torch.from_numpy(self.x[ii,None]).cuda()
                    outputs.append(net(data).cpu().numpy())
        finally:net.fc=old
        return np.concatenate(outputs)

    def metric(self,indexes,scores):
        return ap.metrics(self.labels[indexes],self.classes[scores.argmax(1)],self.classes)

    def finetune(self,fold,train,validation,namespace,pretrained,choice,lr):
        folder=self.root/f'fold{fold}'/choice;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():return ap.read_json(folder/'complete.json')
        ap.setup_torch(self.cfg['seed'])
        net=self.model(namespace,pretrained,True)
        optimizer=torch.optim.Adam(net.parameters(),lr=lr)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.3,patience=8,min_lr=1e-6)
        generator=torch.Generator().manual_seed(self.cfg['seed'])
        batch=self.settings['finetune_batch_size'];best,best_epoch,first=-1.,-1,0
        last=folder/'last.pt'
        if last.exists():
            saved=torch.load(last,map_location='cpu',weights_only=False)
            assert saved['contract_sha256']==ap.sha(self.root/'contract.json')
            net.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
            for state in optimizer.state.values():
                for k,v in state.items():
                    if torch.is_tensor(v):state[k]=v.cuda()
            first,best,best_epoch=saved['epoch']+1,saved['best'],saved['best_epoch']
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);generator.set_state(saved['generator'])
            self.tidy_log(folder,first)
        x=torch.from_numpy(self.x[train,None]).cuda()
        targets=torch.as_tensor(np.searchsorted(self.classes,self.labels[train]),device='cuda')
        amp=self.settings['bf16_training'] and torch.cuda.is_bf16_supported()
        for epoch in range(first,self.settings['finetune_maximum_epochs']):
            if epoch>=self.settings['finetune_minimum_epochs'] and epoch-1-best_epoch>=self.settings['finetune_patience']:break
            tick=time.monotonic();net.train();loss_sum=0.;correct=0
            order=torch.randperm(len(train),generator=generator).numpy()
            batches=[order[i:i+batch] for i in range(0,len(order),batch)]
            if len(batches[-1])==1:batches[-2]=np.concatenate([batches[-2],batches.pop()])
            for indexes in batches:
                ii=torch.as_tensor(indexes,device='cuda');optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                    logits=net(x[ii]);loss=nn.functional.cross_entropy(logits,targets[ii])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite fine-tune loss')
                loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(ii)
                correct+=int((logits.argmax(1)==targets[ii]).sum())
            validation_scores=self.evaluate(net,validation);metric=self.metric(validation,validation_scores)
            if metric['macro_f1']>best:
                best,best_epoch=metric['macro_f1'],epoch
                ap.torch_save(folder/'best.pt',dict(model=net.state_dict(),epoch=epoch,validation=metric,
                               train_indices=train,validation_indices=validation,learning_rate_initial=lr,
                               contract_sha256=ap.sha(self.root/'contract.json')))
            scheduler.step(metric['macro_f1'])
            row=dict(stage='finetuning',method='netclr',fold=fold,choice=choice,epoch=epoch,
                     train_accuracy=correct/len(train),train_loss=loss_sum/len(train),
                     val_accuracy=metric['accuracy'],val_macro_f1=metric['macro_f1'],best_epoch=best_epoch,
                     learning_rate=optimizer.param_groups[0]['lr'],seconds=time.monotonic()-tick)
            ap.torch_save(last,dict(model=net.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                           epoch=epoch,best=best,best_epoch=best_epoch,contract_sha256=ap.sha(self.root/'contract.json'),
                           torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),generator=generator.get_state()))
            self.log(folder,row)
            if epoch%20==0:print(json.dumps(row),flush=True)
        saved=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        result=dict(status='complete',choice=choice,checkpoint=str(folder/'best.pt'),checkpoint_sha256=ap.sha(folder/'best.pt'),
                    validation=saved['validation'],best_epoch=best_epoch,pretrained=False)
        ap.save_json(folder/'complete.json',result)
        del net,optimizer,x,targets;torch.cuda.empty_cache()
        return result

    def fold(self,fold):
        folder=self.root/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():return
        train,validation,test=ap.role_indices(self.manifest,self.split,fold)
        ns=load_netclr(self.cfg,self.x[train])
        pre=self.pretrain(fold,train,ns)
        fits=[self.finetune(fold,train,validation,ns,pre,f'F{i}',lr)
              for i,lr in enumerate(self.settings['finetune_learning_rates'])]
        chosen=max(fits,key=lambda r:r['validation']['macro_f1'])
        pretrained=dict(choice='pretrained-frozen',checkpoint=str(pre),checkpoint_sha256=ap.sha(pre),pretrained=True)
        bank_candidates=[]
        for fit in [pretrained]+fits:
            net=self.model(ns,fit['checkpoint'],fit['pretrained'])
            bank=self.evaluate(net,train,True);query=self.evaluate(net,validation,True)
            np.savez_compressed(folder/(fit['choice']+'-bank.npz'),ids=self.ids[train],labels=self.labels[train],embedding=bank)
            for k in self.settings['bank_k']:
                scores=bank_scores(query,bank,self.labels[train],self.classes,k)
                bank_candidates.append(dict(choice=fit['choice'],k=k,validation=brief(self.metric(validation,scores)),
                                            checkpoint=fit['checkpoint'],pretrained=fit['pretrained']))
            del net;torch.cuda.empty_cache()
        bank_chosen=max(bank_candidates,key=lambda r:r['validation']['macro_f1'])
        selection=dict(fold=fold,classifier=chosen,finetune_candidates=fits,bank=bank_chosen,bank_candidates=bank_candidates,
                       training_ids=self.ids[train].tolist(),validation_ids=self.ids[validation].tolist(),
                       test_used_for_selection=False)
        ap.save_json(folder/'selection.json',selection)
        logits_all=[]
        for _ in range(2):
            net=self.model(ns,chosen['checkpoint'])
            logits_all.append(self.evaluate(net,test));del net;torch.cuda.empty_cache()
        np.testing.assert_array_equal(*logits_all)
        bank_scores_all=[]
        with np.load(folder/(bank_chosen['choice']+'-bank.npz')) as a:
            bank=a['embedding'];np.testing.assert_array_equal(a['ids'],self.ids[train])
        for _ in range(2):
            net=self.model(ns,bank_chosen['checkpoint'],bank_chosen['pretrained'])
            query=self.evaluate(net,test,True)
            bank_scores_all.append(bank_scores(query,bank,self.labels[train],self.classes,bank_chosen['k']))
            del net;torch.cuda.empty_cache()
        np.testing.assert_array_equal(*bank_scores_all)
        np.savez_compressed(folder/'predictions.npz',ids=self.ids[test],indices=test,labels=self.labels[test],candidates=self.classes,
                            classifier_scores=logits_all[0],bank_scores=bank_scores_all[0],
                            classifier_predictions=self.classes[logits_all[0].argmax(1)],
                            bank_predictions=self.classes[bank_scores_all[0].argmax(1)])
        result=dict(status='complete',fold=fold,classifier=brief(self.metric(test,logits_all[0])),
                    bank=brief(self.metric(test,bank_scores_all[0])),reload_exact=True)
        ap.save_json(folder/'complete.json',result);print('NETCLR_FOLD_COMPLETE '+json.dumps(result),flush=True)

    def aggregate(self):
        packets=[];selections=[]
        for fold in range(5):
            folder=self.root/f'fold{fold}'
            with np.load(folder/'predictions.npz') as a:
                packets.append({k:a[k] for k in a.files if k!='candidates'})
            selections.append(ap.read_json(folder/'selection.json'))
        indexes=np.concatenate([p['indices'] for p in packets]);order=np.argsort(indexes)
        np.testing.assert_array_equal(indexes[order],np.flatnonzero(np.isin(self.labels,self.classes)))
        merged={k:np.concatenate([p[k] for p in packets])[order] for k in packets[0]}
        np.savez_compressed(self.out/'out-of-fold.npz',**merged,candidates=self.classes)
        result=dict(status='complete',method='NetCLR author encoder and NetAugment, Skill dataset adaptation',
                    classifier=ap.metrics(merged['labels'],merged['classifier_predictions'],self.classes),
                    bank=ap.metrics(merged['labels'],merged['bank_predictions'],self.classes),
                    bank_is_explicit_adaptation=True,selections=selections,config=self.cfg,
                    pretraining_uses_only_fold_training_flows=True,query_logs_read=False,new_online_calls=0,
                    skillleak_retrained=False,checkpoint_reloads_exact=True)
        ap.save_json(self.out/'result.json',result)
        self.status(stage='complete',result=str((self.out/'result.json').resolve()))
        print('NETCLR_COMPLETE '+json.dumps({k:brief(result[k]) for k in ['classifier','bank']}),flush=True)

    def run(self):
        while True:
            try:lock=ap.gpu_lock(self.cfg['gpu_lock']);lock.__enter__();break
            except OSError:time.sleep(10)
        try:
            if torch.cuda.mem_get_info()[0]<5*1024**3:raise RuntimeError('Less than5GiB free GPU memory')
            for fold in range(5):self.fold(fold)
        finally:lock.__exit__(None,None,None)
        self.aggregate()
