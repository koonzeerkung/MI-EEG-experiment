EEGNet - MODEL FOLDER
==========================================================================

References
  Lawhern VJ et al. EEGNet: a compact convolutional neural network for
  EEG-based brain-computer interfaces. J Neural Eng 2018;15(5):056013.
  doi:10.1088/1741-2552/aace8c
  Wang X et al. An accurate EEGNet-based motor-imagery brain-computer
  interface for low-power edge computing. IEEE MeMeA 2020 (EEGNet on
  PhysioNet EEGMMIDB, subject-independent).

Architecture (model.py), EEGNet-8,2
  input [batch, channels, samples]
  temporal conv 8 filters, kernel 64 (= sfreq/2) -> BatchNorm
  depthwise spatial conv over all channels, 2 per filter, max-norm 1
  BatchNorm -> ELU -> AvgPool 1x4 -> Dropout 0.25
  separable conv (depthwise 1x16 + pointwise 16) -> BatchNorm -> ELU
  AvgPool 1x8 -> Dropout 0.25 -> dense (max-norm 0.25) -> classes
  About 1.7 k parameters (10 channels, 448 samples, 2 classes).

Training defaults (paper): Adam, lr 1e-3, batch 64.

Hyperparameters (SETTINGS "model"): F1 8, D 2, F2 16, dropout 0.25

Run (from the project root; or set "architecture": "EEGNet" in main.py)
  conda run -n eeg python main.py --arch EEGNet --epochs 20
  conda run -n eeg python main.py --arch EEGNet --task lrfr --experiment cv+final
  All settings and outputs: eegpipe/README.txt

Files
  model.py       architecture + REFERENCES + DEFAULTS + build()
  results/       one folder per experiment (summary.txt, folds.csv, ...)
  checkpoints/   models trained on all subjects (experiment final)

Results
  Produced by the experiment runs, not stored here in advance: every run writes
  results/<name>/summary.txt, and python main.py --report (project root)
  collects all runs into report/.
