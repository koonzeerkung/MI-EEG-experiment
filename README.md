# MirinEEG

Motor-imagery decoding for a 14-channel **Emotiv EPOC X** headset. Models are trained and
evaluated on the public **PhysioNet EEG Motor Movement/Imagery Dataset** (EEGMMIDB), reduced to
what the Emotiv records: its 14 electrode positions, 128 Hz, and the same preprocessing that runs
live.

Five model folders share one pipeline (`eegpipe/`): two classic models (Riemannian tangent space,
FBCSP) and three deep models (EEGNet, CNN-LSTM, CNN-BiLSTM). Every experiment is set up in
`main.py`. Runs are deterministic: the same settings on the same machine give identical results.

New to EEG or to this project? Start with [Concepts to understand](#concepts-to-understand).

---

## Quick start

### 1. Get the code and the Python environment

```bash
git clone <this repository> MirinEEG
cd MirinEEG
conda env create -f environment.yml      # creates the environment "eeg" (Python 3.11)
conda activate eeg
```

Without conda, use Python 3.11 and run `pip install -r requirements.txt`. Both files pin the
versions the results were made with, and install PyTorch with CUDA 12.8 on Linux and Windows.

Check that the GPU is visible. This must print `True`:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `False`, see [Troubleshooting](#troubleshooting). Without a GPU, the classic models
and EEGNet still run, but CNN-BiLSTM is far too slow.

### 2. Download and prepare the data (once)

The raw data (1.9 GB zip, 3.4 GB unpacked) and the prepared epochs (650 MB) are too large for
GitHub, so they are not in the repository.

```bash
# download the PhysioNet zip (about 2 GB)
wget -O physionet.zip https://physionet.org/content/eegmmidb/get-zip/1.0.0/
unzip -q physionet.zip -d physionet_dataset
python main.py --build-data physionet_dataset     # about 1-2 min, writes data/
```

On Windows, download the zip in a browser from <https://physionet.org/content/eegmmidb/1.0.0/>
("Download the ZIP file") and unpack it. `--build-data` accepts any folder that contains the
subject folders `S001` ... `S109`, also nested deeper, for example the unpacked zip folder.

`data/` then holds `epochs.npz` (all imagery trials, preprocessed) and `keep.npy` (artefact
mask). The build is deterministic.

### 3. Run the experiment plan

```bash
python run_plan.py --dry-run     # show the 27 runs and which are already done
python run_plan.py               # run everything that is missing, then build the report
```

Finished runs are skipped, so you can stop with Ctrl+C and start again at any time. To run
only part of the plan:

```bash
python run_plan.py --arch TangentSpace EEGNet       # the fast ones first
python run_plan.py --arch CNN-BiLSTM --task lr lrf
```

### 4. Collect the results

```bash
python main.py --report
```

This writes `report/report.txt` (tables per task), `report/all_runs.csv` (one row per run) and
`report/per_class.csv` (precision, recall and F1 per class). `run_plan.py` does this
automatically at the end.

---

## The experiment plan

`run_plan.py` runs **3 tasks x 3 architectures x 3 input types = 27 runs**. Each is a 5-fold
cross-validation grouped by subject.

| Task | Classes | Trials | Chance |
|---|---|---|---|
| `lr` | left fist, right fist | 4,723 | 50 % |
| `lrf` | left fist, right fist, both feet | 7,081 | 33 % |
| `lrfr` | left fist, right fist, both feet, rest | 9,442 | 25 % |

All classes are balanced (about 2,360 trials each). All tasks use motor imagery only; the
real-movement runs are not used.

| Input type | What the model sees | Channels |
|---|---|---|
| electrodes | 10 Emotiv electrodes (frontal AF3/AF4/F7/F8 left out because of eye movements), band-pass 8-30 Hz | 10 |
| filter bank | the same 10 electrodes in 6 bands of 4 Hz (8-12, 12-16, ..., 28-32 Hz), stacked | 60 |
| filter bank + CSP | per band, 4 CSP spatial filters learned from the training subjects of each fold | 24 |

| Architecture | Kind | Reference |
|---|---|---|
| TangentSpace | covariance matrices, tangent space at the Riemannian mean, logistic regression (CPU) | Barachant et al. 2012; per band as in Fang et al. 2022 |
| EEGNet | compact CNN (about 2 k parameters) | Lawhern et al. 2018 |
| CNN-BiLSTM | CNN + residual bidirectional LSTM (about 5.7 M parameters) | Zhang et al. 2023 (CLRNet) |

Fixed settings for every run: window 0.5-4.0 s after the cue, Euclidean alignment per subject,
20 epochs for the deep models, paper hyperparameters for each architecture. The settings are
written out in `run_plan.py`, so editing `main.py` does not change the plan.

### Run time

Measured on an RTX 4070 SUPER (12 GB). The CNN-BiLSTM filter-bank times are estimates.

| Architecture | per run | all 9 runs |
|---|---|---|
| TangentSpace | 0.5-3 min (CPU) | about 15 min |
| EEGNet | 1-7 min | about 30 min |
| CNN-BiLSTM, electrodes | 30-60 min | |
| CNN-BiLSTM, filter bank + CSP | 1-2.5 h | |
| CNN-BiLSTM, filter bank (60 channels) | 2.5-5 h | together about 15-18 h |

`run_plan.py` runs the fast models first and the CNN-BiLSTM filter-bank runs last. Run one
experiment at a time on the GPU; other programs that use the GPU slow training down a lot.

---

## Concepts to understand

What you need to know to run the plan, read the results and write the report, ordered from
basics to details. **Must know** topics are needed to explain the results; the others help
with the discussion. Each topic says where it happens in this repository.

### 1. EEG and motor imagery (must know)

- **EEG:** voltages on the scalp (microvolts) produced by many neurons firing together. Very
  noisy, and it differs a lot between people and between sessions.
- **Motor imagery:** imagining a movement without moving. It changes the brain rhythms over
  the motor cortex.
- **ERD / ERS (event-related desynchronization / synchronization):** imagining a hand movement
  lowers the power of the mu (8-13 Hz) and beta (13-30 Hz) rhythms over the opposite side of
  the head (left hand: right side, near C4; right hand: left side, near C3). Feet act near the
  midline (Cz). Every model here looks for these power changes, which is why the band is
  8-30 Hz.
- **Electrode names (10-20 system):** the letter is the region (F frontal, C central,
  T temporal, P parietal, O occipital), odd numbers are left, even numbers right, z the
  midline.
- **Key fact for this project:** the Emotiv EPOC X has no electrodes over the motor strip
  (no C3, Cz, C4); FC5 and FC6 are the closest. Expect much lower accuracy than papers that
  use 64 channels.

### 2. The dataset and the tasks (must know)

- **PhysioNet EEGMMIDB:** 109 people, 64 channels, 160 Hz, 14 runs each. Runs 4, 8, 12:
  imagine opening and closing the left or right fist. Runs 6, 10, 14: imagine both fists or
  both feet. The annotations are T0 (rest), T1 and T2 (their meaning depends on the run).
  The real-movement runs are not used.
- **Trial window:** each cue lasts about 4 s; the models see 0.5-4.0 s after the cue (the
  first 0.5 s, the reaction to the cue itself, is skipped).
- **Tasks and chance level:** `lr` (2 classes, chance 50 %), `lrf` (3 classes, 33 %), `lrfr`
  (4 classes, 25 %). With more classes the task is harder and chance is lower, so raw
  accuracy cannot be compared across tasks (use kappa, see 8).
- **Why 14 channels at 128 Hz:** the data is reduced to what the Emotiv headset delivers, so
  the trained model can later run on it. Background: `outputs/tutorial/notes/emotiv_target.txt`
  and `class_design.txt`.

### 3. Signal processing (must know)

Where: `eegpipe/preprocess.py`, `eegpipe/build_data.py`, `eegpipe/data.py`.

- **Sampling rate:** 128 samples per second; the highest frequency it can represent (Nyquist)
  is 64 Hz. The data is resampled from 160 to 128 Hz.
- **Band-pass filter:** keeps only one frequency range, here 8-30 Hz.
- **Causal vs zero-phase filter:** a causal filter uses only past samples, so it works live,
  sample by sample. A zero-phase filter (`filtfilt`) also uses future samples, so it is only
  possible offline. This pipeline uses causal filters everywhere, so training data looks
  exactly like live data.
- **Notch filter:** removes 60 Hz power-line noise (the recordings are from the USA).
- **Reference and common average (CAR):** EEG is always a difference between two points.
  CAR subtracts the mean of all channels from every channel at each sample. Side effect: one
  direction in channel space carries no signal any more (the data lose one rank). That is why
  `eegpipe/spatial.py` projects it out before CSP.
- **Epoching:** cutting a fixed window around every cue.
- **Artefacts:** eye blinks and eye movements (large, strongest at the front), muscle activity
  (high frequencies), loose electrodes. Trials with an extreme peak-to-peak amplitude are
  dropped. The frontal channels (AF3, AF4, F7, F8) are left out because an earlier check
  showed models can "cheat" by reading eye movements toward the target on the screen instead
  of motor imagery (`outputs/tutorial/notes/step4_experiment.txt`).
- **Filter bank:** several narrow bands (here 6 bands of 4 Hz between 8 and 32 Hz) instead of
  one wide band, because the most useful band differs between people.

### 4. Differences between people and Euclidean alignment (must know the idea)

- Head shape, brain anatomy and electrode position differ, so the same imagined movement looks
  different in different people. A model trained on other people does worse on a new person
  than a model trained on that person.
- **Euclidean alignment (EA):** for each person, average the covariance matrices of all their
  trials (R) and multiply every trial by R^(-1/2). Afterwards every person's average
  covariance is the identity matrix, so people become more alike. It needs no labels, only
  some recording of the person; live, a short calibration recording.
  Where: `eegpipe/alignment.py`.

### 5. Covariance and CSP: the input types (must know)

- **Spatial covariance matrix:** channels x channels. The diagonal is the power of each
  channel in the band; the other entries show how channels vary together. ERD shows up here.
- **CSP (Common Spatial Patterns):** learns weighted sums of the channels (spatial filters)
  whose output has high power for one class and low power for the other. The outputs are
  **virtual channels**: still time series, so the deep models can use them as input. For
  3 or 4 classes a multi-class version is used. CSP learns from labels, so it is fitted
  inside each fold on training subjects only. Where: `eegpipe/spatial.py`.
- **Shrinkage (Ledoit-Wolf, OAS):** makes covariance estimates stable when there are few
  samples per trial.
- **The three input types** of the plan: electrodes (10 channels, 8-30 Hz), filter bank (the
  10 channels in 6 bands = 60 channels), filter bank + CSP (4 CSP filters per band = 24
  virtual channels). FBCSP (`FBCSP/`) is the classic method behind the last one.

### 6. Riemannian geometry and the tangent space (needed to explain TangentSpace)

- Covariance matrices are symmetric positive definite; they lie on a curved surface, not in
  a flat space, so ordinary averages and distances distort them.
- The TangentSpace model computes the Riemannian mean of all training matrices, maps every
  matrix onto the flat **tangent space** at that mean (a vector of C(C+1)/2 numbers, 55 for
  10 channels), and classifies the vectors with logistic regression. With a filter bank, each
  band gets its own tangent space. Where: `TangentSpace/model.py`.

### 7. Deep learning (must know the basics)

- **Training:** the loss (cross-entropy) measures how wrong the predictions are; the optimizer
  (Adam) changes the weights a little after every **batch** of trials, by an amount set by
  the **learning rate**; one **epoch** is one pass over all training trials.
- **CNN (convolutional network):** a convolution over time acts like a learned frequency
  filter, a convolution over channels like a learned spatial filter. **EEGNet** chains a
  temporal convolution, a depthwise (per-filter) spatial convolution and a separable
  convolution, with very few parameters (about 2,000), designed for EEG.
- **LSTM / BiLSTM:** recurrent networks that read the signal step by step and keep a memory;
  a BiLSTM reads it forwards and backwards. CNN-BiLSTM has millions of parameters.
- **Overfitting:** the training loss keeps falling while the validation score stops
  improving; the model memorizes the training people. Look at `log.txt` / `history.csv`.
  Counter-measures used here: dropout, weight decay, keeping the epoch with the best
  validation score, and a smaller input (CSP). Millions of parameters against a few thousand
  training trials overfit easily.
- **GPU and determinism:** training runs on the GPU (CUDA). Seeds and deterministic
  algorithms make the same settings give the same result on the same machine.

### 8. Evaluation (must know: this is what the report is about)

Where: `eegpipe/evaluation.py`, `eegpipe/report.py`.

- **Training / validation / test:** training subjects teach the weights, validation subjects
  pick the best epoch, test subjects only give the final score and are never used for any
  choice.
- **Data leakage:** any information from the test data used in training or in a choice,
  which makes the score too optimistic. Examples: splitting trials instead of people (the
  same person ends up in training and test), fitting CSP on all data, or choosing settings
  by the test score.
- **Subject-wise k-fold cross-validation:** the 105 subjects are split into 5 groups; each
  group is the test set once, so every subject is tested exactly once on a model that never
  saw them. This matches the real case: a new Emotiv user.
- **Confusion matrix:** rows = true class, columns = predicted class; it shows which classes
  get mixed up.
- **Per class:** **recall** = of all trials of this class, how many were found (was the
  command detected?); **precision** = of all predictions of this class, how many were right
  (is a detected command real?); **F1** = their harmonic mean. For a BCI, low precision of a
  movement class means false commands, for example rest taken as "left".
- **Macro F1:** the average of the per-class F1 scores. **Balanced accuracy:** the average
  recall.
- **Chance level and Cohen's kappa:** chance is 1 / number of classes. Kappa measures how far
  above chance a model is (0 = chance, 1 = perfect), so it can be compared between 2-, 3-
  and 4-class tasks.
- **Mean +- standard deviation over folds:** the spread shows how much the score depends on
  which people are in the test group. A difference smaller than the spread may be luck.
- **Paired comparison:** all models are tested on the same subjects, so they can be compared
  subject by subject (Wilcoxon signed-rank test on the per-subject scores in `trials.csv`).

### 9. Tools (must know to run)

- Command line, conda environments, `git` (clone, add, commit, push), `nvidia-smi` to see
  the GPU.
- Python libraries used: NumPy, pandas, scikit-learn, MNE (reading EEG), pyRiemann
  (covariance matrices), PyTorch (deep learning).

### Questions you should be able to answer in the report

1. Why are people, not trials, split between training and test?
2. Why are the frontal channels left out, and why 8-30 Hz?
3. Why is CSP fitted inside each fold and not once on all data?
4. What does kappa show that accuracy does not, when `lr` (2 classes) is compared with
   `lrfr` (4 classes)?
5. In the `lrfr` confusion matrix, which classes are mixed up most, and what would that mean
   when the model controls a device?
6. Which input type helps which model, and is the difference larger than the spread over
   folds?
7. Why could the real Emotiv headset do worse than these offline numbers?

### Suggested reading

- Pfurtscheller G, Lopes da Silva FH. Event-related EEG/MEG synchronization and
  desynchronization: basic principles. Clin Neurophysiol. 1999;110(11):1842-1857. (ERD/ERS)
- Blankertz B, Tomioka R, Lemm S, Kawanabe M, Müller KR. Optimizing spatial filters for robust
  EEG single-trial analysis. IEEE Signal Process Mag. 2008;25(1):41-56. (CSP)
- Congedo M, Barachant A, Bhatia R. Riemannian geometry for EEG-based brain-computer
  interfaces; a primer and a review. Brain-Computer Interfaces. 2017;4(3):155-174.
- Lotte F, et al. A review of classification algorithms for EEG-based brain-computer
  interfaces: a 10 year update. J Neural Eng. 2018;15(3):031005.
- The model papers under [References](#references), and in this repository: `eegpipe/README.txt`,
  each model folder's `README.txt`, and the step-by-step notes of the data exploration in
  `outputs/tutorial/notes/` (they mention older script names; the code now lives in
  `eegpipe/`).

---

## How a run works

### Preprocessing (`eegpipe/preprocess.py`, `eegpipe/build_data.py`)

1. **Make PhysioNet look like the Emotiv.** Keep the 14 Emotiv positions (AF3, F7, F3, FC5, T7,
   P7, O1, O2, P8, T8, FC6, F4, F8, AF4), 60 Hz notch, resample 160 to 128 Hz, convert to
   microvolts.
2. **The same preprocessing as live use.** Common average of the 14 channels, causal 1-40 Hz
   band-pass on the whole run (causal filters only, so it works sample by sample online).
3. **Cut epochs** from -1 to 4 s around every cue. Labels come from the EDF annotations.
4. **Artefact mask.** A trial is dropped when its peak-to-peak amplitude is more than 3 times
   that subject's median.
5. **Excluded subjects.** S088, S092 and S100 were recorded at a different rate with longer
   cues, and S104 has a run that is too short. This leaves 105 subjects.

Then, for every experiment (`eegpipe/data.py`): keep the 10 non-frontal channels and re-reference
to them, band-pass (or filter bank), crop to 0.5-4 s, and apply Euclidean alignment per subject
(`eegpipe/alignment.py`). The alignment uses no labels.

### Train / validation / test split (`eegpipe/evaluation.py`, `eegpipe/training.py`)

Everything is split **by subject**, so a person's trials never appear on both sides. This
matches the real use case: a new Emotiv user the model has never seen.

```
105 subjects   GroupKFold(5): 5 folds, fixed (not shuffled), about 945 trials each
├── test        21 subjects   used only to score that fold
└── training    84 subjects
    ├── validation   8 subjects (10 %, seed 0)   picks the best epoch
    └── fit         76 subjects                  the model learns from these
```

- **Deep models:** train on the 76 fit subjects for 20 epochs. After every epoch, the macro F1
  on the 8 validation subjects is computed, and the weights of the best epoch are kept.
- **Classic models:** fitted on the 76 subjects to report a validation score, then refitted on
  all 84 training subjects (they select nothing on the validation subjects).
- **CSP input:** fitted on the 76 fit subjects only, then applied to the validation and test
  subjects.
- Over the 5 folds every subject is tested exactly once. All architectures use the same folds
  and validation subjects, so their per-subject scores can be compared directly.

### Reported scores

- **Overall:** macro F1, balanced accuracy and Cohen's kappa, as the mean +- standard deviation
  over the 5 test folds. Kappa corrects for chance, which differs between tasks.
- **Per class:** precision, recall and F1, pooled over all test trials. Recall tells how often a
  command is detected; precision tells how often a detected command is right.
- **Confusion matrix:** in % of the true class (rows = true, columns = predicted).

---

## Output files

Every run writes `<ARCHITECTURE>/results/<run name>/`. The run name is built from the settings,
for example `lrf_nofrontal_fb6x8-32Hz_0.5-4s_e20_csp4`. A finished folder is never overwritten
(a second run gets `_2`).

| File | Content |
|---|---|
| `config.json` | complete settings; repeat with `python main.py --config <this file>` |
| `log.txt` | training log (loss and validation F1 per epoch) |
| `summary.txt` | macro F1, balanced accuracy, kappa, per-class table, confusion matrix, folds |
| `folds.csv` | one row per fold |
| `trials.csv` | every test trial: fold, subject, run, true class, predicted class |
| `history.csv` | loss and validation scores per epoch |

`report/` (from `python main.py --report`) collects all runs; see above.

---

## Running single experiments

Edit the `SETTINGS` block at the top of `main.py` and run `python main.py`, or override settings
on the command line:

```bash
python main.py --list                                   # architectures and their defaults
python main.py --arch EEGNet --task lrf                 # one cross-validation
python main.py --arch EEGNet --set train.lr=1e-4 model.dropout=0.5
python main.py --arch EEGNet --set "data.filter_bank=[[8,12],[12,16],[16,20],[20,24],[24,28],[28,32]]" data.csp_filters=4
python main.py --config EEGNet/results/<run>/config.json  # repeat a run exactly
python main.py --arch EEGNet --task lrfr --experiment final   # train on all subjects, save the model
```

`--set` accepts any key of the `data`, `train` and `model` sections (`data.task`,
`data.channels`, `data.band`, `data.tmin`, `train.epochs`, `train.batch_size`, `train.patience`,
...). Unknown keys stop with an error that lists the valid ones. Full list:
`eegpipe/README.txt`. Each model folder has a `README.txt` with its architecture, hyperparameters
and results.

**Adding an architecture:** create a folder with a `model.py` that defines `build(n_channels,
n_times, n_classes, sfreq, **hyperparameters)` and `REFERENCES`. The contract is in
`eegpipe/architectures.py`.

---

## Results

All results come from running the plan (`python run_plan.py`); none are stored in the
repository in advance. After the runs, `report/report.txt` holds the tables per task, and each
run folder holds its `summary.txt`.

To send the results back through GitHub:

```bash
git add */results report
git commit -m "Results of the report plan"
git push
```

The result folders are small (text and CSV, a few MB in total). Trained final models
(`*/checkpoints/`) are not uploaded.

---

## Reproducibility

- **Deterministic runs:** fixed seeds, `torch.use_deterministic_algorithms(True)`, cuDNN
  benchmark off, and `CUBLAS_WORKSPACE_CONFIG` set in `eegpipe/__init__.py`. Running the same
  settings twice on the same machine gives identical predictions.
- **Other hardware:** a different GPU, driver or library version can change results slightly
  (floating-point order). The conclusions should not change.
- **Fixed splits:** the folds (`GroupKFold`, not shuffled) and the validation subjects (seed 0)
  are the same for every architecture and every machine.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` | Update the NVIDIA driver; if that is not possible, install a PyTorch build for an older CUDA version, e.g. `pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126` |
| `data/epochs.npz missing` | Run step 2 (`python main.py --build-data <folder>`) |
| CUDA out of memory | Close other GPU programs and run one experiment at a time; or lower `train.batch_size` (this changes the results) |
| A run was stopped | Start `run_plan.py` again; the stopped run is redone in a new folder (`_2`), and the report skips the unfinished one |
| Training is very slow | Check `nvidia-smi` for other programs using the GPU; check that the log says `device cuda` |

---

## Repository layout

```
main.py              entry point: SETTINGS, command line, --build-data, --report, --list
run_plan.py          the 27-run report plan (skips finished runs)
eegpipe/             shared pipeline (eegpipe/README.txt)
  preprocess.py        Emotiv channels, causal filters, common average (also for live use)
  build_data.py        raw PhysioNet EDF files to data/epochs.npz + artefact mask
  data.py              task / channel / band / filter-bank selection
  alignment.py         Euclidean alignment per subject
  spatial.py           per-band CSP input (csp_filters)
  config.py            settings and their defaults
  training.py          PyTorch training loop and scikit-learn fitting
  evaluation.py        subject-grouped cross-validation and metrics
  experiment.py        one run: result folder, files, final models
  report.py            collects all runs into report/
TangentSpace/        model.py, README.txt, results/
EEGNet/              model.py, README.txt, results/
CNN-BiLSTM/          model.py, README.txt, results/
CNN-LSTM/            model.py, README.txt, results/   (not in the report plan)
FBCSP/               model.py, README.txt, results/   (not in the report plan)
report/              collected tables (python main.py --report)
outputs/tutorial/    figures, notes and tables of the earlier data exploration
run_all_20epochs.sh  default experiment for 4 architectures (older helper)
environment.yml, requirements.txt
```

Not in the repository (see `.gitignore`): `physionet_dataset/` and `data/` (download and build,
step 2), `*/checkpoints/` (trained final models), and `references/` (paper PDFs, copyrighted).

---

## References

**Dataset**
- Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR. BCI2000: A General-Purpose
  Brain-Computer Interface (BCI) System. IEEE Trans Biomed Eng. 2004;51(6):1034-1043.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research
  Resource for Complex Physiologic Signals. Circulation. 2000;101(23):e215-e220.

**Models and methods**
- Lawhern VJ, et al. EEGNet: a compact convolutional neural network for EEG-based
  brain-computer interfaces. J Neural Eng. 2018;15(5):056013.
- Zhang C, Chu H, Ma M. Decoding Algorithm of Motor Imagery Electroencephalogram Signal Based
  on CLRNet Network Model. Sensors. 2023;23(18):7694. (CNN-BiLSTM)
- Zini S, Bidone F, Napoletano P. A Robust Multi-Branch CNN-LSTM Architecture for Cross-Subject
  Motor Imagery Classification. Sensors. 2026;26(11):3310. (CNN-LSTM)
- Barachant A, Bonnet S, Congedo M, Jutten C. Multiclass Brain-Computer Interface Classification
  by Riemannian Geometry. IEEE Trans Biomed Eng. 2012;59(4):920-928.
- Fang H, Jin J, Daly I, Wang X. Feature Extraction Method Based on Filter Banks and Riemannian
  Tangent Space in Motor-Imagery BCI. IEEE J Biomed Health Inform. 2022;26(6):2504-2514.
- Ang KK, Chin ZY, Zhang H, Guan C. Filter Bank Common Spatial Pattern (FBCSP) in
  Brain-Computer Interface. IJCNN 2008:2390-2397.
- He H, Wu D. Transfer Learning for Brain-Computer Interfaces: A Euclidean Space Data Alignment
  Approach. IEEE Trans Biomed Eng. 2020;67(2):399-410.

Full citations and DOIs are in each model's `REFERENCES` list (`<ARCHITECTURE>/model.py`).
