CNN-BiLSTM - MODEL FOLDER
==========================================================================

Main reference (architecture implemented here)
  Zhang C, Chu H, Ma M. Decoding Algorithm of Motor Imagery
  Electroencephalogram Signal Based on CLRNet Network Model.
  Sensors 2023;23(18):7694. doi:10.3390/s23187694
  Full text: references/Zhang2023_CLRNet_CNN-BiLSTM_Sensors.txt
  CNN + 5-layer BiLSTM with ResNet-style residual links. BCI Competition IV
  2a (9 subjects, 22 channels, 4 classes), WITHIN-subject: 87-89 %.
  Chosen because it states the layer sizes (filters, kernels, BiLSTM units,
  residual links), so it can be rebuilt.

Other reference
  Abdulhussein et al. Subject-Independent Multi-Class Motor Imagery EEG
  Classification Using Hybrid CNN-BiLSTM with Channel Attention. Wasit
  Journal of Engineering Sciences, 2026. Subject-independent (LOSO) CNN-BiLSTM
  on BCI IV 2a. Only the abstract was checked.

Architecture (model.py), as in CLRNet
  trial [batch, channels, 448] treated as a 1 x channels x samples image
  Conv2d 128 3x3 -> Conv2d 128 3x3 -> MaxPool 3x3 (stride 1)
  Conv2d 256 5x5 -> Conv2d 256 5x5 -> MaxPool 3x3 (stride 1) -> Dropout 0.5
  (stride 1 and same padding: size stays channels x samples)
  sequence over time, 256 x channels features per step
  BiLSTM B1..B5, 100 units per direction, all return sequences
  RES1 = B1 + B3, RES2 = RES1 + B5 -> mean over time -> dense -> classes
  About 5.7 M parameters (10 channels, 2 classes).

Choices where the paper is silent
  ReLU after each convolution; how the CNN maps feed the BiLSTM (time steps,
  256 x channels features); mean over time before the dense layer; Adam
  learning rate 1e-4 (1e-3 and 3e-4 did not train: loss stayed at ln 2 and
  the model predicted one class; 1e-4 reached validation F1 0.61 in 3 epochs).

Changes from the paper (Emotiv setting)
  10 non-frontal Emotiv channels x 448 samples at 128 Hz (paper: 22 x 240),
  8-30 Hz causal band-pass instead of wavelet-packet reconstruction,
  Euclidean alignment, subject-independent test instead of within-subject.

Training defaults (paper): Adam, batch 8 (paper: 200 iterations).
Training numerics (not in the paper): full float32 (no mixed precision) and
gradient norm clipped at 1.0. With float16 mixed precision the loss became
NaN by epoch 3 and the model predicted one class only. bfloat16 avoids the
overflow but is 37 times slower on this GPU (1.2 s vs 0.04 s per batch of 8).
Slowest model: about 18-20 s per epoch on an RTX 4070 SUPER. Do not run it
at the same time as CNN-LSTM: both together fill the 12 GB GPU and an epoch
then takes over 4 minutes.

Hyperparameters (SETTINGS "model"): hidden 100, dropout 0.5

Run (from the project root; or set "architecture": "CNN-BiLSTM" in main.py)
  conda run -n eeg python main.py --arch CNN-BiLSTM --epochs 20
  All settings and outputs: eegpipe/README.txt

Results
  Produced by the experiment runs, not stored here in advance: every run writes
  results/<name>/summary.txt, and python main.py --report (project root)
  collects all runs into report/.
