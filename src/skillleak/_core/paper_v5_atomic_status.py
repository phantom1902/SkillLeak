"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import json
import os
from pathlib import Path
import time
import uuid
import numpy as np

def save(path, value):

    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False), encoding='utf8')
    try:
        for attempt in range(9):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if attempt == 8:
                    raise
                time.sleep(min(0.02 * 2 ** attempt, 0.5))
    finally:
        if temp.exists():
            temp.unlink()
