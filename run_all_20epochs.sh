#!/bin/bash
# Default experiment for every architecture: 5-fold cross-validation by subject,
# left vs right fist, 10 non-frontal channels, 8-30 Hz, 0.5-4.0 s, Euclidean
# alignment, 20 epochs. Deterministic: the same settings give the same results.
# Architectures run one after another (two at once fill the 12 GB GPU).
# About 45 min on an RTX 4070 SUPER.
cd "$(dirname "$0")"
for a in TangentSpace EEGNet CNN-LSTM CNN-BiLSTM; do
  conda run --no-capture-output -n eeg python main.py --arch $a --epochs 20 || echo "FAILED $a"
done
echo ALL_DONE
