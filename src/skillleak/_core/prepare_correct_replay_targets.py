"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import json
from collections import OrderedDict

def size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf8'))

def sessions(path):
    contexts = {}
    for line in path.read_text('utf8').splitlines():
        e = json.loads(line)
        ctx = (e.get('sessionId'), e.get('agentId') or 'main')
        value = contexts.setdefault(ctx, dict(messages=OrderedDict(), results={}, extra={}, last=None))
        m = e.get('message', {})
        blocks = m.get('content', []) if isinstance(m, dict) else []
        if not isinstance(blocks, list):
            continue
        if e.get('type') == 'assistant' and m.get('id'):
            ident = m['id']
            value['last'] = ident
            entry = value['messages'].setdefault(ident, {})
            for b in blocks:
                entry[json.dumps(b, sort_keys=True, ensure_ascii=False)] = b
        elif e.get('type') == 'user':
            for b in blocks:
                if b.get('type') == 'tool_result':
                    value['results'][b.get('tool_use_id')] = b
                elif value['last'] is not None and b.get('type') == 'text':
                    value['extra'].setdefault(value['last'], []).append(b)
    return contexts
