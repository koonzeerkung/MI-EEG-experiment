"""Experiment settings: what to run, which architecture, data, training and model hyperparameters.

main.py holds the editable SETTINGS. resolve() fills in everything not given,
in this order (later wins):
    1. pipeline defaults        DataConfig / TrainConfig below
    2. architecture defaults    DEFAULTS in <architecture>/model.py (paper values)
                                and the keyword defaults of its build()
    3. the experiment settings  main.py SETTINGS, --config file, --set options
The resolved settings are saved as config.json in every result folder, so a run
can be repeated exactly:  python main.py --config <ARCH>/results/<name>/config.json
"""
from dataclasses import asdict, dataclass

EXPERIMENTS = {
    "cv": "cross-validation by subject: test subjects are never seen in training",
    "final": "train on all subjects and save the model (for the Emotiv)",
    "cv+final": "both",
}


@dataclass
class DataConfig:
    task: str = "lr"                  # lr | lrf | lrfr  (see data.TASKS)
    channels: str = "nofrontal"       # all14 | nofrontal | frontal  (see data.CHANNEL_SETS)
    tmin: float = 0.5                 # window start, s after the cue
    tmax: float = 4.0                 # window end, s after the cue
    band: tuple | None = (8.0, 30.0)  # extra causal band-pass in Hz, None = keep 1-40 Hz
    filter_bank: list | None = None   # list of [low, high] bands; replaces band; bands are
                                      # stacked on the channel axis (n_bands x channels)
    csp_filters: int | None = None    # per-band CSP virtual channels instead of electrodes
                                      # (fitted per fold on training subjects; spatial.py)
    align: bool = True                # Euclidean alignment per subject
    seed: int = 42                    # rest subsampling (task lrfr)


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"           # adam | adamw
    patience: int | None = None       # early stopping on validation F1; None = run all epochs
    val_fraction: float = 0.1         # share of TRAINING subjects used for validation
    class_weights: bool = True        # weight the loss by inverse class frequency
    amp: bool = True                  # mixed precision on GPU
    amp_dtype: str = "float16"        # float16 | bfloat16
    grad_clip: float | None = None    # clip the gradient norm to this value; None = off
    seed: int = 42


def _merge(section, base, *layers):
    out = dict(base)
    for layer in layers:
        for key, value in (layer or {}).items():
            if key not in base:
                raise KeyError(f"unknown {section} setting {key!r}; valid: {', '.join(base)}")
            out[key] = value
    return out


def resolve(settings, arch):
    """settings dict (main.py SETTINGS or a saved config.json) + architecture module
    -> complete settings with every value filled in."""
    from .architectures import model_defaults
    experiment = settings.get("experiment", "cv")
    if experiment not in EXPERIMENTS:
        raise ValueError(f"experiment must be one of {', '.join(EXPERIMENTS)}, not {experiment!r}")
    d = arch.DEFAULTS
    data = _merge("data", asdict(DataConfig()), d.get("data"), settings.get("data"))
    if data["band"] is not None:
        data["band"] = tuple(float(b) for b in data["band"])
    if data["filter_bank"]:
        data["filter_bank"] = [[float(lo), float(hi)] for lo, hi in data["filter_bank"]]
        data["band"] = None                       # replaced by the filter bank
    train = _merge("train", asdict(TrainConfig()), d.get("train"), settings.get("train"))
    model = _merge("model", model_defaults(arch), d.get("model"), settings.get("model"))
    if "n_bands" in model and model["n_bands"] is None:   # "from the data"
        model["n_bands"] = len(data["filter_bank"]) if data["filter_bank"] else 1
    return {"experiment": experiment, "architecture": arch.NAME, "name": settings.get("name"),
            "folds": int(settings.get("folds", 5)), "data": data, "train": train, "model": model}
