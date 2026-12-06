"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import json
from pathlib import Path
import numpy as np

def source_modes(names):
    sources = json.loads(Path(_release_paths.resolve('skill-paper-confirmation-20261202/sources.json')).read_text())
    fork = np.zeros(45, bool)
    for row in sources:
        lines = (Path(row['source']) / 'SKILL.md').read_text(encoding='utf-8-sig').splitlines()[:40]
        fork[names.index(row['skill'])] = any((line.strip() == 'context: fork' for line in lines))
    return fork
