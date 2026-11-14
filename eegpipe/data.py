"""Load the preprocessed PhysioNet epochs and select what a run needs.

data/epochs.npz (made by build_data.py) is already Emotiv-like: 14 Emotiv
channels, 128 Hz, average reference of the 14 channels, causal 1-40 Hz
band-pass, -1..4 s around each cue. data/keep.npy is the artefact mask.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from .preprocess import EMOTIV_CHANNELS as EMOTIV

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = ROOT / "data" / "epochs.npz"
KEEP = ROOT / "data" / "keep.npy"                   # artefact mask (build_data.py)

TASKS = {"lr": ["left_fist", "right_fist"],
         "lrf": ["left_fist", "right_fist", "both_feet"],
         "lrfr": ["left_fist", "right_fist", "both_feet", "rest"]}
FRONTAL = ["AF3", "F7", "F8", "AF4"]
CHANNEL_SETS = {"all14": EMOTIV,
                "nofrontal": [c for c in EMOTIV if c not in FRONTAL],
                "frontal": FRONTAL}               # eye check: high scores here = eye movements


@dataclass
class Dataset:
    X: np.ndarray          # trials x channels x samples, float32
    y: np.ndarray          # class index into `classes`
    subject: np.ndarray
    run: np.ndarray
    classes: list
    channels: list         # with a filter bank: "<band>:<channel>", band-major order
    sfreq: float
    n_bands: int = 1       # filter bank: X holds n_bands blocks of the same channels


def load_epochs(path=EPOCHS, keep_path=KEEP):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing - build it once with: python main.py --build-data")
    d = np.load(path)
    keep = np.load(keep_path) if Path(keep_path).exists() else np.ones(len(d["y"]), bool)
    return {"X": d["X"][keep], "y": d["y"][keep], "subject": d["subject"][keep],
            "run": d["run"][keep], "classes": [str(c) for c in d["classes"]],
            "ch_names": [str(c) for c in d["ch_names"]],
            "sfreq": float(d["sfreq"]), "tmin": float(d["tmin"])}


def select(epochs, cfg):
    """Pick the task's trials, the channel set, the band and the time window.

    - rest trials (4-class task) are subsampled per subject to the mean size
      of the other classes, so the classes are balanced
    - after dropping channels, the data is re-referenced to the mean of the kept
      channels; otherwise the frontal (eye) signal leaks back in through the
      14-channel average reference
    - the band-pass is causal (like on the live headset) and runs on the whole
      -1..4 s epoch before cropping, so its start-up transient is cut away
    - with a filter bank (cfg.filter_bank, replaces cfg.band) every band is
      filtered the same way and the bands are stacked along the channel axis:
      X = [trials, n_bands * channels, samples], band-major
    """
    rng = np.random.default_rng(cfg.seed)
    names = TASKS[cfg.task]
    codes = [epochs["classes"].index(n) for n in names]
    idx = np.flatnonzero(np.isin(epochs["y"], codes))
    if "rest" in names:
        rest = epochs["classes"].index("rest")
        kept = []
        for s in np.unique(epochs["subject"][idx]):
            si = idx[epochs["subject"][idx] == s]
            r = si[epochs["y"][si] == rest]
            n_other = np.mean([np.sum(epochs["y"][si] == c) for c in codes if c != rest])
            kept += list(si[epochs["y"][si] != rest])
            kept += list(rng.choice(r, int(round(n_other)), replace=False))
        idx = np.sort(np.array(kept))

    channels = CHANNEL_SETS[cfg.channels]
    ch_idx = [epochs["ch_names"].index(c) for c in channels]
    X = epochs["X"][idx][:, ch_idx].astype(np.float64)
    if len(channels) < len(epochs["ch_names"]):
        X -= X.mean(axis=1, keepdims=True)
    times = epochs["tmin"] + np.arange(X.shape[2]) / epochs["sfreq"]
    window = (times >= cfg.tmin - 1e-9) & (times < cfg.tmax - 1e-9)
    bands = getattr(cfg, "filter_bank", None)
    if bands:
        X = np.concatenate([bandpass(X, b, epochs["sfreq"])[:, :, window].astype(np.float32)
                            for b in bands], axis=1)
        labels = [f"{b[0]:g}-{b[1]:g}Hz:{c}" for b in bands for c in channels]
    else:
        if cfg.band is not None:
            X = bandpass(X, cfg.band, epochs["sfreq"])
        X, labels = X[:, :, window].astype(np.float32), channels

    remap = {c: i for i, c in enumerate(codes)}
    y = np.array([remap[v] for v in epochs["y"][idx]])
    return Dataset(X, y, epochs["subject"][idx], epochs["run"][idx], names, labels,
                   epochs["sfreq"], n_bands=len(bands) if bands else 1)


def bandpass(X, band, sfreq):
    """Causal Butterworth band-pass, order 4, along the last axis."""
    return sosfilt(butter(4, band, btype="bandpass", fs=sfreq, output="sos"), X, axis=-1)
