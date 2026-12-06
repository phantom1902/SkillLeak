"""SkillLeak: log-assisted encrypted-traffic Skill fingerprints."""
from pathlib import Path
import sys
# Existing checkpoints refer to these original Python module names.
_CORE=Path(__file__).with_name('_core')
if str(_CORE) not in sys.path:sys.path.insert(0,str(_CORE))
__version__='0.1.0'
