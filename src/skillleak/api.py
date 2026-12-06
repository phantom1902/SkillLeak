"""Public query interface, with no query labels or execution-log inputs."""
from contextlib import contextmanager
from pathlib import Path
import json,os,tempfile
import numpy as np


def resolve_config(path):
    path=Path(path).resolve()
    config=json.loads(path.read_text(encoding='utf-8'))
    def resolve(value):
        if isinstance(value,dict):return {k:resolve(v) for k,v in value.items()}
        if isinstance(value,list):return [resolve(v) for v in value]
        if isinstance(value,str) and value.endswith(('.joblib','.npz')):
            normalized=value.replace('\\','/')
            if normalized.startswith('../work/') and os.environ.get('SKILLLEAK_WORK'):
                return str(Path(os.environ['SKILLLEAK_WORK'])/normalized[len('../work/'):])
            candidate=Path(value)
            return str(candidate if candidate.is_absolute() else (path.parent/candidate).resolve())
        return value
    return resolve(config)


def artifact_paths(config):
    if isinstance(config,dict):
        for v in config.values():yield from artifact_paths(v)
    elif isinstance(config,list):
        for v in config:yield from artifact_paths(v)
    elif isinstance(config,str) and config.endswith(('.joblib','.npz')):yield Path(config)


def load_runtime(config_path):
    config=resolve_config(config_path)
    missing=[str(p) for p in artifact_paths(config) if not p.is_file()]
    if missing:raise FileNotFoundError('Model artifacts are missing:\n'+'\n'.join(missing[:6]))
    import torch
    if not torch.cuda.is_available():raise RuntimeError('The archived neural runtime requires a CUDA-enabled PyTorch installation.')
    from paper_v31_final_runtime import FingerprintRuntime
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with tempfile.TemporaryDirectory(prefix='skillleak-config-') as temp:
        resolved=Path(temp)/'model.json';resolved.write_text(json.dumps(config),encoding='utf-8')
        return FingerprintRuntime(resolved)


def query_from_records(records,query_id='query'):
    records=np.asarray(records,dtype=np.float64)
    if records.ndim!=2 or records.shape[1]!=4 or len(records)==0:
        raise ValueError('Expected nonempty records[n,4]: time, direction, byte length, connection index.')
    if not np.isfinite(records).all() or not np.isin(records[:,1],[0,1]).all():
        raise ValueError('Records must be finite, with direction 0 (upload) or 1 (download).')
    if (records[:,2]<0).any() or (records[:,2]>18432).any():raise ValueError('Invalid TLS record length.')
    from paper_validation_features import features_from_records
    data,reply,hist,event_hist=features_from_records(records)
    return dict(ids=np.asarray([str(query_id)]),data=data,reply=reply,hist=hist,event_hist=event_hist,
                owners=np.zeros(len(reply['response_mass']),np.int64))


def query_from_pcap(pcap,cache,model_hosts):
    from paper_validation_features import records_from_pcap
    records,_=records_from_pcap(pcap,cache,model_hosts)
    return query_from_records(records,Path(pcap).stem)


def write_predictions(path,ids,output):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,ids=np.asarray(ids,dtype=str),scores=output['scores'],
        embedding=output['embedding'],candidate_names=np.asarray(output['candidate_names'],dtype=str))


@contextmanager
def training_lock(work):
    """One serial training process per output tree; never removes another lock."""
    path=Path(work)/'training.lock';path.parent.mkdir(parents=True,exist_ok=True)
    descriptor=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
        yield
    finally:path.unlink(missing_ok=True)
