"""Two models compared in this project.

* EEGNet (Lawhern et al., 2018): compact CNN with temporal, depthwise spatial
  and separable convolutions, ~1.6k parameters with 18 channels.
* CNN-LSTM: 1D convolutions extract local features, a bidirectional LSTM
  models how they evolve within the window.

Both take a batch (B, channels, samples) and return one logit per window.
"""
from __future__ import annotations

import torch
from torch import nn


class EEGNet(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, fs: int = 128,
                 F1: int = 8, D: int = 2, F2: int = 16, dropout: float = 0.25):
        super().__init__()
        k = fs // 2  # temporal kernel: 0.5 s, captures frequencies down to 2 Hz
        self.features = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),  # spatial filters
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_feat = self.features(torch.zeros(1, 1, n_channels, n_samples)).shape[1]
        self.head = nn.Linear(n_feat, 1)

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1))).squeeze(-1)


class CNNLSTM(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, fs: int = 128,
                 hidden: int = 64, dropout: float = 0.3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv1d(cin, cout, 7, padding=3), nn.BatchNorm1d(cout),
                                 nn.ReLU(), nn.MaxPool1d(4))

        self.cnn = nn.Sequential(block(n_channels, 32), block(32, 64), nn.Dropout(dropout))
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h = self.cnn(x).transpose(1, 2)        # (B, steps, 64)
        h, _ = self.lstm(h)
        return self.head(h.mean(dim=1)).squeeze(-1)


MODELS = {"eegnet": EEGNet, "cnnlstm": CNNLSTM}


def build_model(name: str, n_channels: int, n_samples: int, fs: int = 128) -> nn.Module:
    return MODELS[name](n_channels, n_samples, fs=fs)
