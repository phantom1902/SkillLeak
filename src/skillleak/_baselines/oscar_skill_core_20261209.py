"""Pinned Oscar definitions and explicit Skill-data compatibility adapters."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import random
import time

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

import agentprint_skill_baseline as ap
from classic_fingerprint_suite import read_packet_events


def source_modules(config):
    inspection=ap.read_json(config['source_inspection'])
    assert inspection['status']=='verified_and_source_extracted'
    for row in inspection['sources']:
        assert ap.sha(row['path'])==row['sha256'],row['path']
    root=Path(config['author_root'])
    return (ap.load_source(root/'core/model/df.py','_oscar_author_df'),
            ap.load_source(root/'losses.py','_oscar_author_loss'))


def exchange_bursts(direction,ratio=.05):
    # Author 5% burst-exchange logic, parametrized only by input length.
    length=len(direction);sizes=[];signs=[];last=0
    for j in range(1,length):
        if direction[j]!=direction[j-1]:
            sizes.append(j-last);signs.append(direction[j-1]);last=j
        if direction[j]==0:break
    if direction[-1]!=0:
        sizes.append(length-last);signs.append(direction[-1])
    positions=sorted(random.sample(range(len(sizes)),int(len(sizes)*ratio)))
    for p in positions:
        if p+1<len(sizes):
            sizes[p],sizes[p+1]=sizes[p+1],sizes[p]
            signs[p],signs[p+1]=signs[p+1],signs[p]
    result=np.zeros(length,np.int8);index=0
    for size,sign in zip(sizes,signs):
        result[index:index+size]=sign;index+=size
    return result


def merge_traces(direction1,time1,direction2,time2,length=10000):
    # Preserve author <= tie ordering. Ignore padding as an event, retain
    # complete available valid portions until the fixed input limit.
    n1=int(np.count_nonzero(direction1));n2=int(np.count_nonzero(direction2))
    result=np.zeros(length,np.int8);a=b=0
    for j in range(length):
        if a==n1 and b==n2:break
        if b==n2 or (a<n1 and time1[a]<=time2[b]):
            result[j]=direction1[a];a+=1
        else:
            result[j]=direction2[b];b+=1
    return result


def augment_training(direction,timestamps,labels,ids,config):
    random.seed(config['augmentation_seed']);np.random.seed(config['augmentation_seed'])
    n=len(direction)
    exchanged=np.stack([exchange_bursts(x,config['augmentation']['exchange_ratio']) for x in direction])
    values=[direction,exchanged];targets=[labels,labels]
    provenance=[dict(kind='original',source_ids=[str(i)]) for i in ids]
    provenance += [dict(kind='burst_exchange',source_ids=[str(i)]) for i in ids]
    order=np.arange(n)
    for repeat in range(config['augmentation']['mix_passes']):
        order=order[np.random.permutation(n)]
        mixes=[];mixedlabels=[]
        for start in range(0,n-1,2):
            a,b=order[start:start+2]
            mixes.append(merge_traces(direction[a],timestamps[a],direction[b],timestamps[b],config['input_length']))
            mixedlabels.append(np.maximum(labels[a],labels[b]))
            provenance.append(dict(kind='time_merge',pass_index=repeat,source_ids=[str(ids[a]),str(ids[b])]))
        values.append(np.stack(mixes));targets.append(np.stack(mixedlabels))
    return np.concatenate(values),np.concatenate(targets),provenance


def one_input(args):
    row,config=args
    root=Path(config['output'])/'input-cache';root.mkdir(parents=True,exist_ok=True)
    path=root/(row['id']+'.npz')
    if not path.exists():
        t,d=read_packet_events(row);length=config['input_length'];keep=min(len(t),length)
        direction=np.zeros(length,np.int8);stamp=np.zeros(length,np.float64)
        direction[:keep]=d[:keep];stamp[:keep]=t[:keep]
        np.savez_compressed(path,direction=direction,timestamp=stamp,total_packets=len(d))
    with np.load(path) as a:count=int(a['total_packets'])
    return dict(id=row['id'],total_packets=count,retained_packets=min(config['input_length'],count),sha256=ap.sha(path))


def prepare(config):
    root=Path(config['output']);root.mkdir(parents=True,exist_ok=True)
    marker=root/'input-complete.json'
    if marker.exists():
        result=ap.read_json(marker)
        assert ap.sha(root/'inputs.npz')==result['inputs_sha256']
        return result
    manifest=ap.read_json(config['manifest'])
    rows=[r for r in manifest['rows'] if r['label'] in manifest['known']]
    records=[];started=time.monotonic()
    with ProcessPoolExecutor(max_workers=config['workers']) as pool:
        for n,row in enumerate(pool.map(one_input,[(r,config) for r in rows],chunksize=2),1):
            records.append(row)
            if n%200==0 or n==len(rows):
                status=dict(stage='preparing',done=n,total=len(rows),seconds=time.monotonic()-started)
                ap.save_json(root/'status.json',status);print(status,flush=True)
    size=len(manifest['rows']);length=config['input_length']
    x=np.zeros((size,length),np.int8);t=np.zeros((size,length),np.float64)
    for i,row in enumerate(manifest['rows']):
        if row['label'] in manifest['known']:
            with np.load(root/'input-cache'/(row['id']+'.npz')) as a:
                x[i]=a['direction'];t[i]=a['timestamp']
    np.savez_compressed(root/'inputs.npz',direction=x,timestamp=t)
    result=dict(status='complete',records=records,inputs_sha256=ap.sha(root/'inputs.npz'),
                tasks=len(rows),retained_fraction=sum(r['retained_packets'] for r in records)/sum(r['total_packets'] for r in records),
                truncated_tasks=sum(r['total_packets']>length for r in records),query_logs_read=False)
    ap.save_json(marker,result)
    return result


def positive_probabilities(model,query):
    probability=model.predict_proba(query)
    columns=[]
    for p,classes in zip(probability,model.classes_):
        positive=np.flatnonzero(classes==1)
        columns.append(p[:,positive[0]] if len(positive) else np.zeros(len(query)))
    return np.stack(columns,axis=1)


def retrieve(bank,bank_y,proxies,query,k):
    if not 1<=k<=min(len(bank),len(proxies)):
        raise ValueError('Invalid common k for sample and proxy banks')
    first=KNeighborsClassifier(n_neighbors=k,weights='distance',metric='cosine',algorithm='brute',n_jobs=1)
    second=KNeighborsClassifier(n_neighbors=k,weights='distance',metric='cosine',algorithm='brute',n_jobs=1)
    first.fit(bank,bank_y)
    second.fit(proxies,np.eye(len(proxies),dtype=np.int8))
    sample=positive_probabilities(first,query);proxy=positive_probabilities(second,query)
    return 2*sample+proxy,sample,proxy
