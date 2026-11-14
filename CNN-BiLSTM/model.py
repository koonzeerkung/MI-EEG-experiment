"""CNN-BiLSTM with residual connections (CLRNet, Zhang, Chu & Ma 2023).

CNN part (six layers, the EEG trial treated as a 1 x channels x samples image):
    Conv2d 128 3x3 -> Conv2d 128 3x3 -> MaxPool 3x3 stride 1
    Conv2d 256 5x5 -> Conv2d 256 5x5 -> MaxPool 3x3 stride 1 -> Dropout 0.5
    stride 1 and 'same' padding everywhere, so the size stays channels x samples
BiLSTM part: five bidirectional LSTM layers B1..B5, 100 units each, all
    returning sequences; residual (ResNet-style) links RES1 = B1 + B3,
    RES2 = RES1 + B5; dense layer to the classes.
Paper training: Adam, batch 8, 200 iterations; input 22 channels x 240
samples (8-30 Hz content after wavelet-packet reconstruction, EOG removed).

Details the paper leaves open, chosen here:
  - activation after each convolution: ReLU
  - CNN -> BiLSTM: the feature maps [256, channels, time] become a sequence
    over time with 256 x channels features per step
  - B5 input: B4 output; residual sums use the layer outputs
  - dense layer on the mean of the RES2 sequence over time (the paper's
    Dense(4) after return_sequences=True does not say how time is reduced)
  - learning rate 1e-4 (not given in the paper). Tested for 3 epochs on all
    subjects: 1e-3 and 3e-4 stay at loss ln 2 and predict one class only;
    1e-4 reaches validation F1 0.61 by epoch 3
  - training numerics (not in the paper): full float32 (no mixed precision)
    and gradient-norm clipping at 1.0. With float16 the loss became NaN by
    epoch 3 and the model predicted one class only; bfloat16 avoids that but
    runs 37x slower on the RTX 4070 SUPER (1.2 s vs 0.04 s per batch).
Emotiv setting: 10 (or 14) channels x 448 samples at 128 Hz, 8-30 Hz.
"""
import torch
from torch import nn

REFERENCES = [
    "Zhang C, Chu H, Ma M. Decoding Algorithm of Motor Imagery Electroencephalogram Signal "
    "Based on CLRNet Network Model. Sensors. 2023;23(18):7694. doi:10.3390/s23187694 "
    "(CNN + 5-layer BiLSTM + residual links; BCI Competition IV 2a, within-subject, 87-89 %)",
    "Abdulhussein et al. Subject-Independent Multi-Class Motor Imagery EEG Classification Using "
    "Hybrid CNN-BiLSTM with Channel Attention. Wasit Journal of Engineering Sciences, 2026 "
    "(subject-independent CNN-BiLSTM, LOSO on BCI IV 2a; not verified in full text)",
]

DEFAULTS = {"train": {"batch_size": 8, "lr": 1e-4, "optimizer": "adam", "weight_decay": 0.0,
                      "amp": False, "grad_clip": 1.0}}


class CLRNet(nn.Module):
    def __init__(self, n_channels, n_times, n_classes, hidden=100, dropout=0.5):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 128, 3, padding="same"), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding="same"), nn.ReLU(),
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(128, 256, 5, padding="same"), nn.ReLU(),
            nn.Conv2d(256, 256, 5, padding="same"), nn.ReLU(),
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Dropout(dropout))
        sizes = [256 * n_channels] + [2 * hidden] * 4
        self.bilstm = nn.ModuleList(nn.LSTM(n, hidden, batch_first=True, bidirectional=True)
                                    for n in sizes)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):                         # x: [B, C, T]
        B, C, T = x.shape
        f = self.cnn(x.unsqueeze(1))              # [B, 256, C, T]
        seq = f.permute(0, 3, 1, 2).reshape(B, T, 256 * C)
        outs = []
        for lstm in self.bilstm:
            seq, _ = lstm(seq)                    # [B, T, 200]
            outs.append(seq)
        res1 = outs[0] + outs[2]                  # RES1 = B1 + B3
        res2 = res1 + outs[4]                     # RES2 = RES1 + B5
        return self.fc(res2.mean(dim=1))


def build(n_channels, n_times, n_classes, sfreq, hidden=100, dropout=0.5):
    """Hyperparameters: BiLSTM units per direction, dropout after the CNN."""
    return CLRNet(n_channels, n_times, n_classes, hidden=hidden, dropout=dropout)
