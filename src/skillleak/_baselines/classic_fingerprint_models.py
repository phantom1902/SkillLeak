"""PyTorch ports of frozen author DF/Tik-Tok and Var-CNN architectures.

Sources and exact adaptation notes are recorded in the experiment plan and
01_literature/search_logs/skillleak-baselines-20261207/author-code/.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SamePool(nn.Module):
    def __init__(self, kernel, stride):
        super().__init__(); self.kernel = kernel; self.stride = stride

    def forward(self, x):
        length = x.shape[-1]
        pad = max((math.ceil(length / self.stride) - 1) * self.stride + self.kernel - length, 0)
        return F.max_pool1d(F.pad(x, (pad // 2, pad - pad // 2), value=-float('inf')), self.kernel, self.stride)


class DF(nn.Module):
    def __init__(self, classes, tiktok=False, length=5000):
        super().__init__(); blocks = []; previous = 1
        for i, width in enumerate([32, 64, 128, 256]):
            activation = nn.ELU if i == 0 else nn.ReLU
            blocks += [nn.Conv1d(previous, width, 8, padding='same'), nn.BatchNorm1d(width, eps=.001, momentum=.01), activation(),
                       nn.Conv1d(width, width, 8, padding='same'), nn.BatchNorm1d(width, eps=.001, momentum=.01), activation(),
                       SamePool(8, 4), nn.Dropout(.1)]
            previous = width; length = math.ceil(length / 4)
        self.blocks = nn.Sequential(*blocks)
        drops = [.5, .7] if tiktok else [.7, .5]
        self.head = nn.Sequential(nn.Linear(length * 256, 512), nn.BatchNorm1d(512, eps=.001, momentum=.01), nn.ReLU(), nn.Dropout(drops[0]),
                                  nn.Linear(512, 512), nn.BatchNorm1d(512, eps=.001, momentum=.01), nn.ReLU(), nn.Dropout(drops[1]), nn.Linear(512, classes))
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None: nn.init.zeros_(module.bias)

    def forward(self, x, metadata=None):
        value = self.blocks(x[:, None])
        # Keras Flatten on channels-last sequences.
        return self.head(value.transpose(1, 2).flatten(1))


class CausalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel=3, stride=1, dilation=1):
        super().__init__(); self.pad = dilation * (kernel - 1)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, stride=stride, dilation=dilation, bias=False)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, width, stage, block):
        super().__init__()
        stride = 2 if stage > 0 and block == 0 else 1
        dilation = (1, 2) if block == 0 else (4, 8)
        self.main = nn.Sequential(CausalConv(in_channels, width, stride=stride, dilation=dilation[0]),
            nn.BatchNorm1d(width, eps=1e-5, momentum=.01), nn.ReLU(),
            CausalConv(width, width, dilation=dilation[1]), nn.BatchNorm1d(width, eps=1e-5, momentum=.01))
        self.skip = nn.Sequential(nn.Conv1d(in_channels, width, 1, stride=stride, bias=False), nn.BatchNorm1d(width, eps=1e-5, momentum=.01)) if block == 0 else nn.Identity()

    def forward(self, x):
        return F.relu(self.main(x) + self.skip(x))


class VarCNN(nn.Module):
    """One author-default sequence+metadata branch; combine two at scoring."""
    def __init__(self, classes):
        super().__init__()
        self.begin = nn.Sequential(nn.ConstantPad1d(3, 0), nn.Conv1d(1, 64, 7, stride=2, bias=False),
                                   nn.BatchNorm1d(64, eps=1e-5, momentum=.01), nn.ReLU(), SamePool(3, 2))
        layers = []; previous = 64
        for stage, width in enumerate([64, 128, 256, 512]):
            for block in range(2):
                layers.append(ResidualBlock(previous, width, stage, block)); previous = width
        self.blocks = nn.Sequential(*layers)
        self.metadata = nn.Sequential(nn.Linear(7, 32), nn.BatchNorm1d(32, eps=.001, momentum=.01), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(544, 1024), nn.BatchNorm1d(1024, eps=.001, momentum=.01), nn.ReLU(), nn.Dropout(.5), nn.Linear(1024, classes))
        for module in self.modules():
            if isinstance(module, nn.Conv1d): nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight); nn.init.zeros_(module.bias)

    def forward(self, x, metadata):
        sequence = self.blocks(self.begin(x[:, None])).mean(-1)
        return self.head(torch.cat([sequence, self.metadata(metadata)], 1))
