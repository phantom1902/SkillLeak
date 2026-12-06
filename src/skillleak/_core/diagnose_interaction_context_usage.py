"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import json
from collections import OrderedDict
from prepare_balanced_context_native import key

def accounting(path):
    messages = OrderedDict()
    for line in path.read_text('utf8').splitlines():
        e = json.loads(line)
        m = e.get('message', {})
        if e.get('type') != 'assistant' or not isinstance(m, dict) or (not m.get('id')):
            continue
        item = messages.setdefault((key(e), m['id']), {})
        for field, value in (m.get('usage') or {}).items():
            if isinstance(value, (int, float)) and value >= 0:
                item[field] = max(item.get(field, 0), value)
    return messages
