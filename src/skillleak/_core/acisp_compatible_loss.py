"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths

def cross_prompt_loss(logits, labels, prompts):
    same = labels[:, None] == labels[None, :]
    cross = prompts[:, None] != prompts[None, :]
    positive = same & cross
    eligible = positive.any(1)
    allowed = ~same | cross
    if not eligible.any():
        return logits.sum() * 0
    lp = logits[eligible].masked_fill(~allowed[eligible], -10000.0).log_softmax(1)
    p = positive[eligible]
    return -((lp * p).sum(1) / p.sum(1)).mean()
