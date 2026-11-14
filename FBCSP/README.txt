FBCSP - MODEL FOLDER (Filter Bank Common Spatial Pattern, classic model)
==========================================================================

References
  Ang KK, Chin ZY, Zhang H, Guan C. Filter Bank Common Spatial Pattern
  (FBCSP) in Brain-Computer Interface. IJCNN 2008, pp. 2390-2397.
  doi:10.1109/IJCNN.2008.4634130
  Ang KK, Chin ZY, Wang C, Guan C, Zhang H. Filter bank common spatial
  pattern algorithm on BCI competition IV datasets 2a and 2b. Front
  Neurosci 2012;6:39. doi:10.3389/fnins.2012.00039
  He H, Wu D. Euclidean alignment, IEEE TBME 2020;67(2):399-410.

Model (model.py, KIND "sklearn")
  1. filter bank (pipeline, data.filter_bank): 6 causal Butterworth bands,
     8-12, 12-16, 16-20, 20-24, 24-28, 28-32 Hz, each filtered on the whole
     -1..4 s epoch, then cropped to 0.5-4.0 s; stacked as [trials, 6 x 10, 448].
     Below 8 Hz left out (eye movements), above 32 Hz (muscle).
     Euclidean alignment per subject AND per band.
  2. CSP per band: the signal-free direction left by re-referencing to the
     10 kept channels is projected out first, then 4 filters (2 pairs,
     Ledoit-Wolf shrinkage), log-variance -> 24 features
  3. MIBIF selection: k_best features by mutual information (seeded), plus
     the paired filter of each (2 classes)
  4. LDA
  CSP and selection are fitted on the training subjects of each fold only.
  Hyperparameters (SETTINGS "model"): n_bands 6, n_filters 4, k_best 4,
  reg "ledoit_wolf", pair True, seed 0. n_bands must match data.filter_bank.

Run (from the project root; or set "architecture": "FBCSP" in main.py)
  conda run -n eeg python main.py --arch FBCSP
  conda run -n eeg python main.py --arch FBCSP --set model.k_best=24 model.pair=False
  conda run -n eeg python main.py --arch FBCSP --set "data.filter_bank=[[8,13],[13,20],[20,30]]" model.n_bands=3
  About 1.3 min for 5 folds (CPU). Deterministic (checked: two runs identical).

Results
  Produced by the experiment runs, not stored here in advance: every run writes
  results/<name>/summary.txt, and python main.py --report (project root)
  collects all runs into report/.
