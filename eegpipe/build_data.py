"""Build data/epochs.npz and data/keep.npy from the raw PhysioNet EDF files (run once).

    python main.py --build-data                 (raw data in physionet_dataset/)
    python main.py --build-data <folder>        (any folder that contains S001 ... S109,
                                                 also nested, e.g. the unzipped PhysioNet zip)

Per imagery run of every kept subject:
  1. make PhysioNet look like the Emotiv EPOC X hardware: keep its 14 channels,
     60 Hz notch, resample 160 -> 128 Hz, volts -> microvolts
  2. our own preprocessing, identical to live use (preprocess.py): common
     average of the 14 channels, causal 1-40 Hz band-pass on the whole run
  3. cut -1..4 s around every cue and label it from the run type:
       runs 4, 8, 12   imagery  T1 left fist   T2 right fist
       runs 6, 10, 14  imagery  T1 both fists  T2 both feet       T0 = rest
     (real-movement runs 3/5/7/9/11/13 and baselines 1/2 are not used)
Artefact mask (keep.npy): a trial is dropped if its peak-to-peak amplitude
(0-4 s, largest channel) is above 3 x the median of that subject.

Labels come from the EDF annotations; the .edf.event files are truncated for
some subjects. Excluded subjects: S088, S092, S100 (recorded at 128 Hz with
longer cues) and S104 (run 8 too short).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocess import EMOTIV_CHANNELS, SFREQ, OnlineFilter, common_average, preprocess

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "physionet_dataset"
OUT = ROOT / "data"

EXCLUDE = ["S088", "S092", "S100", "S104"]
RUN_TYPE = {4: "lr", 8: "lr", 12: "lr",      # imagery left / right fist
            6: "ff", 10: "ff", 14: "ff"}     # imagery both fists / both feet
LABEL = {("lr", "T0"): "rest", ("lr", "T1"): "left_fist", ("lr", "T2"): "right_fist",
         ("ff", "T0"): "rest", ("ff", "T1"): "both_fists", ("ff", "T2"): "both_feet"}
CLASSES = ["rest", "left_fist", "right_fist", "both_fists", "both_feet"]
TMIN, TMAX = -1.0, 4.0                        # s around the cue
N_TIMES = int(round((TMAX - TMIN) * SFREQ))   # 640 samples
PTP_FACTOR = 3.0                              # artefact rule: ptp > 3 x subject median


def load_run(path):
    """EDF -> (14 x samples array in uV at 128 Hz, annotations)."""
    import mne
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    mne.datasets.eegbci.standardize(raw)
    raw.pick(EMOTIV_CHANNELS).reorder_channels(EMOTIV_CHANNELS)
    assert raw.ch_names == EMOTIV_CHANNELS
    raw.notch_filter(60, verbose="ERROR")      # the Emotiv notches 50/60 Hz in hardware
    raw.resample(SFREQ, verbose="ERROR")       # 160 -> 128 Hz (annotations stay in s)
    return raw.get_data() * 1e6, raw.annotations


def cut_epochs(x, annotations):
    """Cut [TMIN, TMAX) around every annotation onset; skip windows that run
    past the start or end of the recording."""
    out = []
    for onset, desc in zip(annotations.onset, annotations.description):
        start = int(round((onset + TMIN) * SFREQ))
        if start < 0 or start + N_TIMES > x.shape[1]:
            continue
        out.append((x[:, start:start + N_TIMES], desc, onset))
    return out


def artefact_mask(ptp, subject, factor=PTP_FACTOR):
    """True = keep. Relative to each subject, so naturally large signals are not dropped."""
    med = pd.Series(ptp).groupby(subject).transform("median").to_numpy()
    return ptp <= factor * med


def check_online_filter(x):
    """Live (chunk by chunk) filtering must equal offline filtering."""
    live = OnlineFilter()
    chunks = [live(common_average(x[:, i:i + 32])) for i in range(0, x.shape[1], 32)]
    return float(np.abs(preprocess(x) - np.concatenate(chunks, axis=1)).max())


def find_raw(raw_dir):
    """The folder that holds S001 ... S109 (the PhysioNet zip nests it a few levels deep)."""
    raw_dir = Path(raw_dir)
    if any(p.is_dir() for p in raw_dir.glob("S[0-9][0-9][0-9]")):
        return raw_dir
    for p in sorted(raw_dir.rglob("S001")):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError(f"no subject folders S001 ... S109 found in {raw_dir} - download the "
                            "PhysioNet EEG Motor Movement/Imagery Dataset first (see README.md)")


def build(raw_dir=RAW, out_dir=OUT, log=print):
    raw_dir, out_dir = find_raw(raw_dir), Path(out_dir)
    subjects = sorted(p.name for p in raw_dir.glob("S[0-9][0-9][0-9]")
                      if p.is_dir() and p.name not in EXCLUDE)
    log(f"{len(subjects)} subjects from {raw_dir}")
    x, _ = load_run(raw_dir / subjects[0] / f"{subjects[0]}R04.edf")
    log(f"check: max |offline - live filter| = {check_online_filter(x):.2e} uV")

    X, y, subj, run_ids, onsets, flat = [], [], [], [], [], []
    for s in subjects:
        for run, rtype in RUN_TYPE.items():
            x, ann = load_run(raw_dir / s / f"{s}R{run:02d}.edf")
            flat += [(s, run, ch) for ch, sd in zip(EMOTIV_CHANNELS, x.std(axis=1)) if sd < 1.0]
            for ep, desc, onset in cut_epochs(preprocess(x), ann):
                X.append(ep.astype(np.float32))
                y.append(CLASSES.index(LABEL[(rtype, desc)]))
                subj.append(int(s[1:]))
                run_ids.append(run)
                onsets.append(onset)
        log(f"  {s}: {len(y)} trials so far")
    X = np.stack(X)
    y, subj, run_ids, onsets = map(np.array, (y, subj, run_ids, onsets))
    log(f"flat channels (std < 1 uV): {flat or 'none'}")

    t0 = int(round(-TMIN * SFREQ))                       # sample of the cue
    ptp = np.ptp(X[:, :, t0:], axis=2).max(axis=1)       # 0-4 s, largest channel
    keep = artefact_mask(ptp, subj)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "epochs.npz", X=X, y=y, subject=subj, run=run_ids, onset=onsets,
             ptp=ptp, classes=CLASSES, ch_names=EMOTIV_CHANNELS, sfreq=SFREQ, tmin=TMIN)
    np.save(out_dir / "keep.npy", keep)
    log(f"saved {out_dir / 'epochs.npz'}: X {X.shape} ({X.nbytes / 1e6:.0f} MB), "
        f"{len(np.unique(subj))} subjects; keep.npy drops {int((~keep).sum())} trials")
    return out_dir
