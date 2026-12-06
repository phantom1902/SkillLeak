"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from pathlib import Path
from datetime import datetime
import json
from prepare_staged_collection import load, save, sha

def registration_log(run, output, stage_root=None, skill=None):
    run = Path(run)
    output = Path(output)
    files = [e for e in load(run / 'session/session_manifest.json')['files'] if e['path'].endswith('.jsonl')]
    if not files:
        raise ValueError('No original native transcript')
    for entry in files:
        path = run / entry['path']
        if not path.resolve().is_relative_to(run.resolve()):
            raise ValueError('Native path escaped run')
        if entry.get('sha256') and sha(path) != entry['sha256']:
            raise ValueError('Changed native transcript')
    if len(files) == 1:
        return run / files[0]['path']
    root = Path(stage_root) if stage_root is not None else run.parents[3]
    auth = root / 'native-fork-authorization.json'
    if not auth.exists():
        raise ValueError('Multiple native logs need original Skill-fork authorization')
    grant = load(auth)
    if grant.get('approved_by') != 'user' or skill not in grant.get('cases', []):
        raise ValueError('Skill fork is not authorized')
    main = [e for e in files if '/subagents/' not in e['path']]
    if len(main) != 1:
        raise ValueError('Expected one main transcript and native Skill-fork logs')
    output.mkdir(parents=True, exist_ok=True)
    target = output / (run.name + '-registration.jsonl')
    receipt = output / (run.name + '-registration-provenance.json')
    provenance = {'original_transcripts': files, 'authorization_sha256': sha(auth), 'skill': skill, 'role': 'A registration only', 'no_synthetic_events': True}
    if target.exists() and receipt.exists():
        previous = load(receipt)
        if previous.get('inputs') != provenance or previous.get('merged_sha256') != sha(target):
            raise ValueError('Changed registration derivative')
        return target
    events = []
    seen = {}
    for entry in sorted(files, key=lambda e: e['path']):
        for number, line in enumerate((run / entry['path']).read_text(encoding='utf-8-sig').splitlines()):
            event = json.loads(line)
            uid = event.get('uuid')
            canonical = json.dumps(event, ensure_ascii=False, sort_keys=True)
            if uid in seen:
                if seen[uid] != canonical:
                    raise ValueError('Conflicting original event ID')
                continue
            if uid:
                seen[uid] = canonical
            stamp = event.get('timestamp')
            key = datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp() if stamp else float('inf')
            events.append((key, entry['path'], number, event))
    events.sort(key=lambda row: row[:3])
    target.write_text(''.join((json.dumps(row[3], ensure_ascii=False) + '\n' for row in events)), encoding='utf8')
    save(receipt, dict(inputs=provenance, merged_sha256=sha(target), events=len(events)))
    return target
