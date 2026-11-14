eegpipe - SHARED PIPELINE FOR ALL ARCHITECTURES
==========================================================================

Run everything through main.py in the project root (see its SETTINGS block;
setup and the full report plan: README.md in the project root):
  python main.py                        run SETTINGS
  python main.py --list                 architectures + defaults
  python main.py --build-data [FOLDER]  make data/ from the raw PhysioNet files (once)
  python main.py --report               collect all finished runs into report/
  python run_plan.py                    the 27-run report plan (skips finished runs)

Settings (main.py SETTINGS, a saved config.json via --config, or --set)
  experiment     cv | final | cv+final
                   cv     5-fold cross-validation grouped by subject: the test
                          subjects are never seen in training (like a new user)
                   final  train on all subjects, save <ARCH>/checkpoints/<name>.*
  architecture   any top-level folder with a model.py:
                   EEGNet, CNN-LSTM, CNN-BiLSTM, TangentSpace, FBCSP
  name           result folder <ARCH>/results/<name>/ (auto-named if None;
                 an existing folder is never overwritten: _2, _3, ...)
  folds          number of subject folds (5)
  data           task (lr | lrf | lrfr), channels (nofrontal | all14 | frontal),
                 band (Hz or None), tmin, tmax (s after the cue), align,
                 filter_bank (list of [low, high]; replaces band; bands are
                 stacked on the channel axis band-major, EA per band; works
                 for every architecture, FBCSP sets it by default),
                 csp_filters (F: per-band CSP spatial filters turn the
                 electrodes into bands x F virtual channels, still time series;
                 fitted inside each fold on the training subjects minus the
                 validation subjects; saved with final models; spatial.py)
  train          epochs batch_size lr weight_decay optimizer patience
                 val_fraction class_weights amp amp_dtype grad_clip seed
  model          keyword arguments of build() in <ARCH>/model.py; a model
                 hyperparameter n_bands = None is filled with the number of
                 filter-bank bands (1 without a filter bank)
Values not given come from the architecture's paper defaults (model.py
DEFAULTS and build() defaults), then from config.py. The resolved settings are
saved as config.json in the result folder.

Reproducibility
  Same settings give exactly the same result (checked: every architecture run
  twice gives identical predictions and training curves). training.py seeds
  Python, NumPy and PyTorch from train.seed and allows only deterministic
  GPU algorithms (cuDNN deterministic, CUBLAS_WORKSPACE_CONFIG). Identical
  numbers need the same hardware and library versions (conda env "eeg").

Pipeline (in order)
  1. build_data      physionet_dataset/ EDF -> data/epochs.npz (14 Emotiv
                     channels, 60 Hz notch, 128 Hz, common average, causal
                     1-40 Hz, -1..4 s around each imagery cue) + data/keep.npy
                     (drop trials with peak-to-peak > 3 x subject median)
  2. data.select     task classes (rest subsampled per subject in lrfr),
                     channel set re-referenced to the kept channels, causal
                     band-pass on the whole epoch, then the time window
  3. alignment       Euclidean alignment per subject (no labels needed)
     + spatial       optional per-band CSP input (csp_filters); the
                     signal-free direction left by re-referencing is projected
                     out first (otherwise CSP can pick it as a filter)
  4. evaluation      GroupKFold by subject
     + training      validation = 10 % of the training subjects; macro F1 on
                     them is the training-time measure; the epoch with the best
                     validation F1 is kept (early stopping on it if patience);
                     class-weighted loss; mixed precision (float16, or off /
                     bfloat16 per architecture); optional gradient clipping;
                     non-finite batches skipped and counted; sub-window outputs
                     averaged. sklearn models: fit, validation F1, refit on all
                     training subjects.
  5. experiment      writes results/ and checkpoints/; load_final() loads a
                     saved model for live use
  6. report          collects every finished run (folds.csv, trials.csv,
                     config.json) into report/report.txt, all_runs.csv and
                     per_class.csv

Defaults (deployable on the Emotiv)
  task lr, channels nofrontal (no AF3 AF4 F7 F8), 8-30 Hz, 0.5-4.0 s, EA on.
  1-40 Hz input and frontal channels let deep models read eye movements
  toward the screen target (79 %, see outputs/tutorial/step4_summary.txt);
  that would not carry over to the headset.

Outputs  <ARCH>/results/<name>/
  config.json  log.txt  summary.txt  folds.csv  trials.csv  history.csv
  summary.txt: macro F1 / balanced accuracy / kappa (mean +- std over folds),
  precision / recall / F1 per class (pooled over all test trials), folds,
  confusion matrix. trials.csv: fold, subject, run, y_true, y_pred (runs made
  before 2026-11-14 have no fold column).
  final models: <ARCH>/checkpoints/<name>.pt (torch) or .joblib (sklearn)
                + <name>.json (settings, classes, channels, live-use recipe)

Live use (Emotiv): preprocess.OnlineFilter + common_average give exactly the
same signal chunk by chunk as offline (checked in build_data).
