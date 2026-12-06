"""Fixed-budget training for the released method; no baseline/search queue."""
from pathlib import Path
import copy,gc,json
import joblib
import numpy as np
import torch
import _release_paths as paths
from .api import training_lock,load_runtime
from .metrics import evaluate

BASE_STAGES=('members','relations','initial-readout','physical','conditional-readout','reference','execution-bank','verifiers')
FINAL_STAGES=('calibration','enrollment','decoder','matched-logs','verifier')


def save(path,value):
    from paper_v3_grouped_data import save_json
    save_json(path,value)


def inputs(fold):
    root=paths.WORK_ROOT/'base'/f'fold{fold}'
    manifest,data=joblib.load(root/'event-inputs.joblib')
    bank=joblib.load(root/'execution/main-bank.joblib')
    return root,manifest,data,bank


def release():
    gc.collect();torch.cuda.empty_cache()


def calibration(fold):
    from run_paper_v4_improvement import bundle,native_head,role_inputs,parent_score
    from paper_v3_runtime import CurrentModel,reference_scores
    from paper_v3_grouped_train import histogram_input
    from paper_validation_main import encode_queries,score_encoded
    from run_interaction_joint_classifier import NAMES,predict
    from paper_v4_canonical_measurement import canonical_infer
    from paper_v4_reliability import select_gate
    from pooled_skill_model import standardized_scores as Z
    root,m,data,bank=inputs(fold)
    folder=paths.WORK_ROOT/'calibration'/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reliable_native.joblib').exists():return
    model=CurrentModel(bundle(root));head=native_head(bank,folder)
    _,_,reply,owners,hist=joblib.load(root/'aligned-inputs.joblib')
    indices=np.array([i for i,r in enumerate(m['rows']) if r['split']=='validation' and r['label'] in m['known']])
    query=role_inputs(m,data,reply,owners,hist,histogram_input(m['rows']),indices)
    enc=encode_queries(bank,query['data'],query['event_hist'])
    parts=score_encoded(bank,enc,use_flow_support=False)
    vectors=np.stack([np.stack([a['vectors'][n] for n in NAMES],1) for a in enc['members']],1)
    execution=parts['execution']+.20*(Z(predict(head,vectors))-parts['head'])
    loading=canonical_infer(model.ma,model.measure,model.banks,query)
    reference=reference_scores(model.artifacts['reference_uncertainty'],model.banks,model.catalog,model.artifacts['reply_semantics'],query)
    _,features=parent_score(model,enc,execution,loading,reference)
    labels=np.array([m['rows'][i]['label'] for i in indices]);groups=np.array([m['rows'][i]['group'] for i in indices])
    artifact,decision=select_gate(features,labels,groups,np.array(m['known']))
    joblib.dump(artifact,folder/'reliable_native.joblib')
    decision.update(fitted_ids=[m['rows'][i]['id'] for i in indices],outer_fold=fold,training_role='known-class calibration only')
    save(folder/'selection.json',decision)


def enrollment(fold):
    from paper_validation_main import member_inputs
    from paper_v8_enrollment_encoder import fit,encode
    from run_interaction_joint_classifier import NAMES
    _,m,data,bank=inputs(fold);rows=m['rows']
    gallery=np.asarray(bank['gallery_indices']);support=np.asarray(bank['train_indices'])
    labels=np.array([rows[i]['label'] for i in gallery]);groups=np.array([rows[i]['group'] for i in gallery])
    compact={k:data[k][gallery] for k in ('flow_x','flow_mask','native_x','native_mask','pairs')}
    for j,member in enumerate(bank['members']):
        train=np.asarray(member['support_indices']);positions=np.searchsorted(gallery,train)
        flow_positions=np.searchsorted(support,train)
        net,_,ctx,view=member_inputs(member['artifact'],member['context_artifact'],compact,positions)
        branches=dict(net.branches,context=ctx)
        for name in NAMES:
            folder=paths.WORK_ROOT/'enrollment'/f'fold{fold}'/f'member{j}'/name;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'model.joblib').exists():continue
            a,branch=fit(branches[name],view[name]['flow'][positions],view[name]['flow_mask'][positions],
                view[name]['native'],view[name]['native_mask'],labels[positions],labels,groups[positions],groups,positions,
                member['vectors'][name]['flow'][flow_positions],member['vectors'][name]['native'],np.array(member['known']),folder)
            a.update(flow_ids=[rows[i]['id'] for i in train],native_ids=[rows[i]['id'] for i in gallery],fold=fold,member=j,branch=name)
            joblib.dump(a,folder/'model.joblib')


def decoder(fold):
    from paper_validation_main import member_inputs
    from paper_v9_event_sequence import fit
    from run_paper_v9_event_sequence import coordinates,features
    from run_interaction_joint_classifier import NAMES
    _,m,data,bank=inputs(fold);rows=m['rows']
    gallery=np.asarray(bank['gallery_indices']);support=np.asarray(bank['train_indices']);pos=np.searchsorted(gallery,support)
    compact={k:data[k][gallery] for k in ('flow_x','flow_mask','native_x','native_mask','pairs')}
    labels=np.array([rows[i]['label'] for i in support]);groups=np.array([rows[i]['group'] for i in support])
    for j,member in enumerate(bank['members']):
        folder=paths.WORK_ROOT/'decoder'/f'fold{fold}'/f'member{j}';folder.mkdir(parents=True,exist_ok=True)
        if (folder/'model.joblib').exists():continue
        net,_,ctx,view=member_inputs(member['artifact'],member['context_artifact'],compact,pos)
        base,native=coordinates(view,'flow'),coordinates(view,'native')
        x=features(compact['flow_x'],base,member['artifact'])
        cuts=np.r_[0,np.cumsum([view[n]['flow'].shape[-1] for n in NAMES])]
        fields=[list(range(int(a),int(b))) for a,b in zip(cuts[:-1],cuts[1:])]
        a,_=fit(x[pos],base[pos],native[pos],compact['flow_mask'][pos],compact['native_mask'][pos],compact['pairs'][pos],labels,groups,np.array(m['known']),fields,'sequence',folder)
        a.update(flow_ids=[rows[i]['id'] for i in support],semantic_member_known=member['known'],fold=fold,member=j)
        joblib.dump(a,folder/'model.joblib')


def matched_logs(fold):
    from paper_validation_main import member_inputs
    from paper_v9_event_sequence import Residual,apply_residual
    from paper_v12_matched_observation import fit,apply
    from paper_v8_enrollment_encoder import encode
    from run_paper_v9_event_sequence import coordinates,features
    from run_interaction_joint_classifier import NAMES
    _,m,data,bank=inputs(fold);rows=m['rows']
    gallery=np.asarray(bank['gallery_indices']);support=np.asarray(bank['train_indices']);pos=np.searchsorted(gallery,support)
    compact={k:data[k][gallery] for k in ('flow_x','flow_mask','native_x','native_mask','pairs')}
    labels=np.array([rows[i]['label'] for i in support]);groups=np.array([rows[i]['group'] for i in support])
    for j,member in enumerate(bank['members']):
        folder=paths.WORK_ROOT/'matched-logs'/f'fold{fold}'/f'member{j}'/'all30';folder.mkdir(parents=True,exist_ok=True)
        if (folder/'native-embeddings.npz').exists() and (folder/'model.joblib').exists():continue
        net,_,ctx,view=member_inputs(member['artifact'],member['context_artifact'],compact,pos)
        base,native=coordinates(view,'flow'),coordinates(view,'native')
        decoded=joblib.load(paths.WORK_ROOT/'decoder'/f'fold{fold}'/f'member{j}'/'model.joblib')
        residual=Residual(decoded['input_width'],decoded['output_width'],'sequence');residual.load_state_dict(decoded['state'])
        predicted=apply_residual(residual,features(compact['flow_x'][pos],base[pos],member['artifact']),base[pos],compact['flow_mask'][pos])
        a=fit(native[pos],predicted,compact['pairs'][pos],labels,groups,np.array(m['known']),decoded['fields'],folder)
        a.update(flow_ids=[rows[i]['id'] for i in support]);joblib.dump(a,folder/'model.joblib')
        corrected=apply(a,native);branches=dict(net.branches,context=ctx);vectors={}
        for k,name in enumerate(NAMES):
            branch=copy.deepcopy(branches[name])
            branch.load_state_dict(joblib.load(paths.WORK_ROOT/'enrollment'/f'fold{fold}'/f'member{j}'/name/'model.joblib')['state'])
            vectors['enrollment_'+name]=encode(branch,corrected[:,:,decoded['fields'][k]],compact['native_mask'])
        np.savez_compressed(folder/'native-embeddings.npz',ids=np.asarray([rows[i]['id'] for i in gallery]),**vectors)


def verifier(fold):
    import run_paper_v19_current_local_verifier as current
    root,m,data,bank=inputs(fold)
    folder=paths.WORK_ROOT/'verifier'/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'current_tokens_continue/model.joblib').exists():return
    _,arrays,_,_=current.prepare_arrays(bank,data,fold,folder)
    parent=joblib.load(root/'verifier/joint/verifier.joblib')['state']
    parent={k:v for k,v in parent.items() if not k.startswith(('joint.','readout.'))}
    dest=folder/'current_tokens_continue';dest.mkdir(exist_ok=True)
    artifact,_=current.fit(arrays,parent,np.array(m['known']),dest)
    artifact['train_ids']=[m['rows'][int(i)]['id'] for i in bank['train_indices']]
    joblib.dump(artifact,dest/'model.joblib')


def train_fold(fold,stage):
    import paper_v3_grouped_train as base
    if stage=='prepare':
        from paper_v3_grouped_data import prepare_fold
        prepare_fold(fold,paths.WORK_ROOT/'base');return
    if not torch.cuda.is_available():raise RuntimeError('CUDA PyTorch is required for the archived training recipe.')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    (paths.WORK_ROOT/'base').mkdir(parents=True,exist_ok=True)
    stages=('base',*FINAL_STAGES) if stage=='all' else (stage,)
    with training_lock(paths.WORK_ROOT):
        for name in stages:
            print(f'fold={fold} stage={name}',flush=True)
            if name=='base':
                for inner in BASE_STAGES:base.run(fold,paths.WORK_ROOT/'base',inner)
            else:{'calibration':calibration,'enrollment':enrollment,'decoder':decoder,'matched-logs':matched_logs,'verifier':verifier}[name](fold)
            release()


def main_experiment(output):
    from paper_v3_grouped_train import make_query_inputs,histogram_input
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    packets=[];folds=[];names=None
    for fold in range(5):
        root=paths.WORK_ROOT/'base'/f'fold{fold}'
        m,data=joblib.load(root/'event-inputs.joblib')
        _,_,reply,owners,hist=joblib.load(root/'aligned-inputs.joblib')
        qi=np.array([i for i,r in enumerate(m['rows']) if r['split']=='test'])
        flat=make_query_inputs(m,data,reply,owners,hist,qi)
        query=dict(ids=np.asarray(flat['ids']),data={k:flat[k] for k in ('flow_x','flow_mask','native_x','native_mask')},
            reply=flat['reply'],owners=flat['owners'],hist=flat['hist'],event_hist=histogram_input(m['rows'])[qi])
        runtime=load_runtime(paths.REPO_ROOT/'configs'/f'fold{fold}.json')
        result=runtime.score_features(query);names=result['candidate_names']
        truth=np.array([m['rows'][i]['label'] for i in qi])
        # Truth is supplied only to the evaluator, after scoring.
        metric=evaluate(result['scores'],truth,m['known'],query['ids']);folds.append(dict(fold=fold,**metric))
        np.savez_compressed(output/f'fold{fold}.npz',ids=query['ids'],labels=truth,scores=result['scores'],embedding=result['embedding'])
        packets.append((query['ids'],truth,result['scores']))
        del runtime,data,query,result;release()
    ids=np.concatenate([a[0] for a in packets]);labels=np.concatenate([a[1] for a in packets]);scores=np.concatenate([a[2] for a in packets])
    if len(ids)!=2130 or len(set(ids))!=2130:raise ValueError('Main protocol expects exactly 2,130 unique out-of-fold queries.')
    pooled=evaluate(scores,labels,m['known'],ids)
    np.savez_compressed(output/'oof.npz',ids=ids,labels=labels,scores=scores)
    save(output/'result.json',dict(method='SkillLeak',pooled=pooled,folds=folds,candidate_names=names))
    print(json.dumps({k:pooled[k] for k in ('seen','unseen','macro_f1')},indent=2))
