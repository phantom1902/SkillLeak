"""Load inspected definitions from pinned recent-baseline author sources."""
from pathlib import Path
import ast
import bisect
import hashlib
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import agentprint_skill_baseline as ap


def verify_sources(config):
    rows = ap.read_json(config['author_manifest'])
    for row in rows:
        p = Path(row['local_path'])
        data = p.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest() == row['blob_sha']
        assert ap.sha(p) == row['sha256']
    return rows


def load_netclr(config, training_x=None):
    root = Path(config['author_code'])/'netclr/artifacts/src/NetCLR'
    # Extract definitions only, never execute notebook data loading or commands.
    names = {'DFNet', 'DFsimCLR', 'Augmentor', 'find_bursts'}
    tree = ast.parse('\n'.join(''.join(c.get('source',[])) for c in ap.read_json(root/'pre-training.ipynb')['cells'] if c['cell_type']=='code'))
    selected = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in selected} == names
    namespace = dict(nn=nn, torch=torch, F=F, np=np, random=random, bisect=bisect)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(root/'pre-training.ipynb'),'exec'),namespace)
    if training_x is not None:
        # Fit the augmentation distribution strictly inside this fold's training role.
        rng = np.random.default_rng(config['seed'])
        indexes = rng.choice(len(training_x),size=min(1000,len(training_x)),replace=False)
        sizes = [int(burst[2]) for i in indexes for burst in namespace['find_bursts'](training_x[i]) if burst[2]>0]
        if not sizes:
            raise ValueError('No outgoing bursts in training role')
        maximum = max(sizes)
        count,bins = np.histogram(sizes,bins=max(1,maximum-1))
        cdf = np.zeros_like(bins)
        cdf[1:] = np.cumsum(count/count.sum())
        namespace.update(outgoing_burst_sizes=sizes,max_outgoing_burst_size=maximum,OUTGOING_BURST_SIZE_CDF=cdf)
    return namespace




def make_augmentor(namespace, accelerated=True):
    augmentor = namespace['Augmentor']()
    if accelerated:
        import numba
        # Compile the unchanged author loop. Integer direction/burst counts also
        # satisfy Python3.12 random.randint, which no longer accepts integral floats.
        compiled = numba.njit(namespace['find_bursts'])
        compiled(np.array([1,-1,0],dtype=np.int64))
        augmentor.find_bursts = lambda x: compiled(np.asarray(x,dtype=np.int64))
    return augmentor


def info_nce(features, temperature=.5):
    if len(features)%2:
        raise ValueError('Two aligned views required')
    batch = len(features)//2
    values = F.normalize(features.float(),dim=1)
    similarity = values@values.T
    diagonal = torch.eye(2*batch,dtype=torch.bool,device=features.device)
    matches = torch.arange(2*batch,device=features.device)%batch
    positive = matches[:,None] == matches[None,:]
    positive = positive[~diagonal].view(2*batch,-1)
    similarity = similarity[~diagonal].view(2*batch,-1)
    logits = torch.cat([similarity[positive].view(2*batch,1),similarity[~positive].view(2*batch,-1)],dim=1)/temperature
    return F.cross_entropy(logits,torch.zeros(2*batch,dtype=torch.long,device=features.device))


def bank_scores(query, bank, bank_labels, classes, k=1):
    if k<1 or k>len(bank):
        raise ValueError('Invalid neighbor count')
    query = query/np.maximum(np.linalg.norm(query,axis=1,keepdims=True),1e-12)
    bank = bank/np.maximum(np.linalg.norm(bank,axis=1,keepdims=True),1e-12)
    similarities = query@bank.T
    # Stable bank order is the deterministic tie rule; no query labels used.
    order = np.argsort(-similarities,axis=1,kind='stable')[:,:k]
    scores = np.zeros((len(query),len(classes)),np.float64)
    label_columns = np.searchsorted(classes,bank_labels)
    for i, indexes in enumerate(order):
        for j in indexes:
            scores[i,label_columns[j]] += 1/k
        # Resolve equal-vote classes by similarity, at a scale below one vote.
        for c in np.unique(label_columns[indexes]):
            scores[i,c] += 1e-7*float(similarities[i,indexes[label_columns[indexes]==c]].max()+1)/2
    return scores
