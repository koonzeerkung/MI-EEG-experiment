"""Multi-branch CNN-LSTM (Zini, Bidone & Napoletano 2026).

The trial is cut into S non-overlapping sub-windows of L samples. For each of 4
branches (one temporal kernel size each):
    2 x ConvBlock = [Conv1d(C->C, k, same) GroupNorm ReLU Conv1d(C->C, k, same) GroupNorm ReLU MaxPool(2)]
    applied to every sub-window -> flatten to C * L/4 features per sub-window
    single-layer LSTM (hidden 768) over the S sub-windows
The 4 LSTM output sequences are concatenated (late fusion) and a shallow MLP
(Linear 384, BatchNorm, ReLU, Dropout 0.5, Linear K) classifies EVERY sub-window.
Training loss is computed on all sub-windows; the trial prediction is the mean
of the sub-window logits (both handled by eegpipe.training).
Paper training: AdamW, lr 2.89e-4, weight decay 5.82e-4, batch 16, up to 40
epochs, early stopping patience 10 on validation accuracy.

Changes for the 14-channel Emotiv setting (the paper used 64 channels at 160 Hz):
  - sampling rate 128 Hz: kernel sizes scaled from {7, 13, 25, 31} samples at
    160 Hz to {5, 11, 21, 25} at 128 Hz (same 40-200 ms receptive fields)
  - GroupNorm(8, C) needs C divisible by 8; with 10 or 14 channels the number of
    groups is the largest divisor of C that is <= 8 (10 -> 5, 14 -> 7, 4 -> 4)
  - window 0.5-4.0 s after the cue, so sub-windows of 0.5 s (S = 7, L = 64)
    instead of 4 x 1 s; the paper reports similar accuracy for 1, 2 and 4 s
"""
import torch
from torch import nn

REFERENCES = [
    "Zini S, Bidone F, Napoletano P. A Robust Multi-Branch CNN-LSTM Architecture for "
    "Cross-Subject Motor Imagery Classification. Sensors. 2026;26(11):3310. "
    "doi:10.3390/s26113310 (PhysioNet EEGMMI, 105 subjects, 5-fold subject-independent; "
    "code: github.com/unimib-islab/EEG-BCI-Cross-Subject-Motor-Imagery)",
    "Zhang D, Yao L, Zhang X, Wang S, Chen W, Boots R, Benatallah B. Cascade and Parallel "
    "Convolutional Recurrent Neural Networks on EEG-based Intention Recognition for Brain "
    "Computer Interface. AAAI 2018;32(1). doi:10.1609/aaai.v32i1.11496 "
    "(earlier CNN-LSTM on PhysioNet; segment-level random split, not subject-independent)",
]

DEFAULTS = {"train": {"batch_size": 16, "lr": 2.89e-4, "weight_decay": 5.82e-4,
                      "optimizer": "adamw"}}

KERNELS_160HZ = (7, 13, 25, 31)
SUBWINDOW_S = 0.5


def odd_kernel(k160, sfreq):
    """Kernel with the same duration at `sfreq`, rounded to the nearest odd size."""
    return 2 * round((k160 * sfreq / 160 - 1) / 2) + 1


def n_groups(c, max_groups=8):
    return max(g for g in range(1, max_groups + 1) if c % g == 0)


class ConvBlock(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        g = n_groups(c)
        self.net = nn.Sequential(
            nn.Conv1d(c, c, k, padding="same"), nn.GroupNorm(g, c), nn.ReLU(),
            nn.Conv1d(c, c, k, padding="same"), nn.GroupNorm(g, c), nn.ReLU(),
            nn.MaxPool1d(2, 2))

    def forward(self, x):
        return self.net(x)


class Branch(nn.Module):
    def __init__(self, c, sub_len, k, hidden):
        super().__init__()
        self.conv = nn.Sequential(ConvBlock(c, k), ConvBlock(c, k))
        self.lstm = nn.LSTM(c * (sub_len // 4), hidden, batch_first=True)

    def forward(self, x):                       # x: [B, S, C, L]
        B, S, C, L = x.shape
        f = self.conv(x.reshape(B * S, C, L))   # [B*S, C, L/4]
        out, _ = self.lstm(f.reshape(B, S, -1)) # [B, S, hidden]
        return out


class MultiBranchCNNLSTM(nn.Module):
    def __init__(self, n_channels, n_times, n_classes, sfreq=128, hidden=768, mlp=384, dropout=0.5,
                 subwindow_s=SUBWINDOW_S):
        super().__init__()
        self.sub_len = int(round(subwindow_s * sfreq))
        if n_times % self.sub_len or self.sub_len % 4:
            raise ValueError(f"{n_times} samples cannot be cut into sub-windows of {self.sub_len}")
        self.kernels = [odd_kernel(k, sfreq) for k in KERNELS_160HZ]
        self.branches = nn.ModuleList(Branch(n_channels, self.sub_len, k, hidden) for k in self.kernels)
        self.head = nn.Sequential(
            nn.Linear(4 * hidden, mlp), nn.BatchNorm1d(mlp), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp, n_classes))

    def forward(self, x):                       # x: [B, C, T]
        B, C, T = x.shape
        S = T // self.sub_len
        x = x.reshape(B, C, S, self.sub_len).permute(0, 2, 1, 3)   # [B, S, C, L]
        h = torch.cat([br(x) for br in self.branches], dim=-1)      # [B, S, 4*hidden]
        return self.head(h.reshape(B * S, -1)).reshape(B, S, -1)    # [B, S, K] per sub-window


def build(n_channels, n_times, n_classes, sfreq, hidden=768, mlp=384, dropout=0.5,
          subwindow_s=SUBWINDOW_S):
    """Hyperparameters: LSTM hidden size per branch, MLP width, dropout, sub-window
    length in s (the window must split into whole sub-windows)."""
    return MultiBranchCNNLSTM(n_channels, n_times, n_classes, sfreq, hidden=hidden, mlp=mlp,
                              dropout=dropout, subwindow_s=subwindow_s)
