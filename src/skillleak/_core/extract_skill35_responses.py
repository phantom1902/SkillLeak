"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths

def groups(records, gap):
    out = []
    for t, n in records:
        if not out or t - out[-1][1] > gap:
            out.append([t, t, n])
        else:
            out[-1][1] = t
            out[-1][2] += n
    return [r for r in out if r[2] > 512]
