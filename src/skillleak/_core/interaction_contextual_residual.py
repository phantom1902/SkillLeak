"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
from torch import nn

class ContextResidual(nn.Module):

    def __init__(self, width, out):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.1))
        self.sequence = nn.GRU(48, 32, batch_first=True, bidirectional=True)
        self.output = nn.Linear(64, out)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, mask):
        length = mask.sum(1)
        h = self.input(x)
        packed = nn.utils.rnn.pack_padded_sequence(h, length.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.sequence(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        return self.output(h) * mask[:, :, None]
