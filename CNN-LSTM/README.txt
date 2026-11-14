CNN-LSTM - MODEL FOLDER
==========================================================================

Main reference (architecture implemented here)
  Zini S, Bidone F, Napoletano P. A Robust Multi-Branch CNN-LSTM Architecture
  for Cross-Subject Motor Imagery Classification. Sensors 2026;26(11):3310.
  doi:10.3390/s26113310. Full text: references/Zini2026_MultiBranch_CNN-LSTM_Sensors.txt
  Why this one: it uses the same dataset (PhysioNet EEGMMI, the same 105
  subjects), strictly subject-independent 5-fold CV, and tests transfer to a
  wearable EEG headset - the closest match to our Emotiv goal.
  Their results (64 channels, 160 Hz, broadband): left/right 82.6 %,
  4-class 74.1 %; EEGNet baseline (Wang et al. 2020) 82.3 % / 65.3 %.

Other reference
  Zhang D et al. Cascade and Parallel Convolutional Recurrent Neural Networks
  on EEG-based Intention Recognition for Brain Computer Interface. AAAI 2018.
  doi:10.1609/aaai.v32i1.11496. PDF: references/Zhang2018_Cascade_Parallel_CRNN_AAAI.pdf
  Classic CNN-LSTM on PhysioNet (2D electrode mesh -> 3 conv layers -> FC 1024
  -> 2 LSTM layers of 64 -> FC). Its 98 % comes from 62 ms segments split at
  random, so neighbouring segments of the same trial are in train and test;
  not comparable to a new-user test. Not implemented for that reason, and a
  10 x 11 electrode mesh is mostly empty with 14 Emotiv channels.

Architecture (model.py), as in Zini et al.
  trial [batch, channels, 448] cut into 7 sub-windows of 0.5 s (64 samples)
  4 branches, temporal kernels 5 / 11 / 21 / 25 samples (40-200 ms):
    2 x ConvBlock [Conv1d C->C, GroupNorm, ReLU, Conv1d C->C, GroupNorm,
                   ReLU, MaxPool 2]  per sub-window -> C x 16 features
    LSTM, hidden 768, over the 7 sub-windows
  concatenate the 4 LSTM outputs -> Linear 384, BatchNorm, ReLU, Dropout 0.5
  -> Linear to classes, for EVERY sub-window
  loss on all sub-windows; trial prediction = mean of the sub-window logits
  About 12.6 M parameters (10 channels, 2 classes).

Changes from the paper (Emotiv setting)
  - 128 Hz instead of 160 Hz: kernels {7,13,25,31} scaled to {5,11,21,25}
  - GroupNorm(8, C) needs C divisible by 8: groups = largest divisor of C
    up to 8 (10 channels -> 5, 14 -> 7)
  - window 0.5-4.0 s -> 7 sub-windows of 0.5 s (paper: 4 x 1 s of a 4 s
    trial; it reports similar accuracy for 1, 2 and 4 s)
  - 8-30 Hz, 10 non-frontal channels, Euclidean alignment (pipeline
    defaults); the paper used per-channel z-scoring with training statistics

Training defaults (paper): AdamW, lr 2.89e-4, weight decay 5.82e-4, batch 16
(paper: up to 40 epochs, early stopping patience 10).

Hyperparameters (SETTINGS "model"): hidden 768, mlp 384, dropout 0.5, subwindow_s 0.5

Run (from the project root; or set "architecture": "CNN-LSTM" in main.py)
  conda run -n eeg python main.py --arch CNN-LSTM --epochs 20
  conda run -n eeg python main.py --arch CNN-LSTM --epochs 40 --set train.patience=10 --task lrfr --experiment cv+final
  All settings and outputs: eegpipe/README.txt

Results
  Produced by the experiment runs, not stored here in advance: every run writes
  results/<name>/summary.txt, and python main.py --report (project root)
  collects all runs into report/.
