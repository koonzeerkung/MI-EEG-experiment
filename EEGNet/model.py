"""EEGNet-8,2 (compact CNN for EEG).

Architecture follows Lawhern et al. 2018:
    temporal conv (F1 = 8 filters, kernel = sfreq / 2 samples)  -> BatchNorm
    depthwise spatial conv over all channels (D = 2 per filter, max-norm 1) -> BatchNorm -> ELU
    average pool 1x4 -> dropout
    separable conv (depthwise 1x16 + pointwise to F2 = 16) -> BatchNorm -> ELU
    average pool 1x8 -> dropout -> flatten -> dense (max-norm 0.25) -> classes
Dropout 0.25 (the paper's value for cross-subject training), Adam, lr 1e-3.
"""
import torch
from torch import nn

REFERENCES = [
    "Lawhern VJ, Solon AJ, Waytowich NR, Gordon SM, Hung CP, Lance BJ. EEGNet: a compact "
    "convolutional neural network for EEG-based brain-computer interfaces. J Neural Eng. "
    "2018;15(5):056013. doi:10.1088/1741-2552/aace8c",
    "Wang X, Hersche M, Tomekce B, Kaya B, Magno M, Benini L. An accurate EEGNet-based "
    "motor-imagery brain-computer interface for low-power edge computing. IEEE MeMeA 2020. "
    "(EEGNet on PhysioNet EEGMMIDB, 5-fold subject-independent; baseline in Zini et al. 2026)",
]

DEFAULTS = {"train": {"batch_size": 64, "lr": 1e-3, "optimizer": "adam", "weight_decay": 0.0}}


class EEGNet(nn.Module):
    def __init__(self, n_channels, n_times, n_classes, sfreq=128, F1=8, D=2, F2=16, dropout=0.25):
        super().__init__()
        k = int(sfreq // 2)
        self.features = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
            nn.Flatten())
        with torch.no_grad():
            n_feat = self.features(torch.zeros(1, 1, n_channels, n_times)).shape[1]
        self.classifier = nn.Linear(n_feat, n_classes)
        self.spatial = self.features[2]

    def forward(self, x):                       # x: [batch, channels, samples]
        return self.classifier(self.features(x.unsqueeze(1)))

    @torch.no_grad()
    def apply_constraints(self):
        """Max-norm constraints from the paper (called after every optimizer step)."""
        self.spatial.weight.data = torch.renorm(self.spatial.weight.data, 2, 0, 1.0)
        self.classifier.weight.data = torch.renorm(self.classifier.weight.data, 2, 0, 0.25)


def build(n_channels, n_times, n_classes, sfreq, F1=8, D=2, F2=16, dropout=0.25):
    """Hyperparameters: F1 temporal filters, D spatial filters per temporal filter,
    F2 separable filters, dropout rate."""
    return EEGNet(n_channels, n_times, n_classes, sfreq, F1=F1, D=D, F2=F2, dropout=dropout)
