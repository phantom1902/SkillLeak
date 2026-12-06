"""Portable data/work paths for the released method components."""
from pathlib import Path
import os
REPO_ROOT=Path(__file__).resolve().parents[3]
DATA_ROOT=Path(os.environ.get('SKILLLEAK_DATA',REPO_ROOT/'data')).resolve()
WORK_ROOT=Path(os.environ.get('SKILLLEAK_WORK',REPO_ROOT/'work')).resolve()
PREFIXES={
 'skill-pooled-20261130': DATA_ROOT/'pooled',
 'skill-balanced-20261130': DATA_ROOT/'balanced',
 'skill-interaction-representation-20261201': DATA_ROOT/'interaction',
 'skill-paper-frozen-v3-20261203/experiment/P1': WORK_ROOT/'base',
 'skill-paper-experiments-20261203/P1': WORK_ROOT/'base',
 'skill-paper-frozen-v3-20261203': WORK_ROOT/'base-archive',
 'skill-paper-experiments-20261203': WORK_ROOT/'base-parent',
 'skill-paper-improvement-20261203': WORK_ROOT/'calibration',
 'skill-paper-v8-20261203': WORK_ROOT/'enrollment',
 'skill-paper-v11-20261203': WORK_ROOT/'decoder',
 'skill-paper-v12-20261203': WORK_ROOT/'matched-logs',
 'skill-paper-v19-local-verifier-20261203': WORK_ROOT/'verifier',
 'skill-paper-validation-20261202': WORK_ROOT/'validation-bundle',
 'skill-generalization-8575-20261202': WORK_ROOT/'auxiliary',
 'skill-paper-confirmation-20261202': DATA_ROOT/'collection-metadata',
}
def resolve(value):
 value=value.replace('\\','/')
 for prefix in sorted(PREFIXES,key=len,reverse=True):
  if value==prefix or value.startswith(prefix+'/'):
   return PREFIXES[prefix]/value[len(prefix):].lstrip('/')
 raise ValueError('Unmapped artifact role: '+value)
