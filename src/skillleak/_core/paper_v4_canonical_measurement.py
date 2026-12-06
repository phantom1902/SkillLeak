"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from improve_skill_task_measurement import infer as original_infer

def task_slice(inputs, index):
    selected = np.flatnonzero(np.asarray(inputs['owners']) == index)
    if not len(selected):
        raise ValueError('Task has no response events')
    return dict(ids=[inputs['ids'][index]], reply={key: value[selected] for key, value in inputs['reply'].items()}, hist=inputs['hist'][selected], owners=np.zeros(len(selected), np.int64))

def canonical_infer(artifact, net, banks, inputs):
    return np.concatenate([original_infer(artifact, net, banks, task_slice(inputs, i)) for i in range(len(inputs['ids']))])
