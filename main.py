"""MirinEEG - run one motor-imagery experiment (PhysioNet EEGMMIDB as Emotiv EPOC X data).

Edit SETTINGS below, then run (inside the conda environment "eeg", see README.md):
    python main.py

Command-line options override SETTINGS for a single run:
    python main.py --arch CNN-LSTM --name lstm_test --epochs 20
    python main.py --experiment final --set train.lr=1e-4 model.dropout=0.3 data.task=lrfr
    python main.py --config EEGNet/results/<name>/config.json     repeat a saved run
    python main.py --list                                          architectures + defaults
    python main.py --build-data [FOLDER]                           make data/ from the raw PhysioNet
                                                                   files (once; default physionet_dataset/)
    python main.py --report                                        collect all results into report/
The full report plan (3 tasks x 3 architectures x 3 inputs) is run by run_plan.py.
"""
import argparse
import ast
import copy
import json

SETTINGS = {
    # ---- what to run -------------------------------------------------------
    "experiment": "cv",           # cv        5-fold cross-validation by subject (test subjects unseen)
                                  # final     train on all subjects, save the model for the Emotiv
                                  # cv+final  both
    "architecture": "EEGNet",     # folder name: EEGNet | CNN-LSTM | CNN-BiLSTM | TangentSpace | FBCSP
    "name": None,                 # experiment name = result folder <architecture>/results/<name>/
                                  # None: built from the settings, e.g. lr_nofrontal_8-30Hz_0.5-4s_e20
    "folds": 5,

    # ---- data --------------------------------------------------------------
    "data": {
        "task": "lr",             # lr = left vs right fist | lrf = + both feet | lrfr = + rest
        "channels": "nofrontal",  # nofrontal (10, no eye channels) | all14 | frontal (eye check)
        "band": (8, 30),          # causal band-pass in Hz; None = keep 1-40 Hz
        # "filter_bank": [[8, 12], [12, 16], ...],  # replaces band: bands stacked on the
        #                         channel axis (FBCSP sets this itself)
        # "csp_filters": 4,       # per-band CSP virtual channels instead of electrodes
        #                         (fitted per fold on training subjects; any architecture)
        "tmin": 0.5,              # window start, s after the cue
        "tmax": 4.0,              # window end, s after the cue
        "align": True,            # Euclidean alignment per subject
    },

    # ---- training hyperparameters -----------------------------------------
    # Only the keys listed here change; all others keep the architecture's
    # paper defaults (see python main.py --list). Available keys:
    #   epochs batch_size lr weight_decay optimizer (adam|adamw) patience
    #   val_fraction class_weights amp amp_dtype grad_clip seed
    "train": {
        "epochs": 20,
    },

    # ---- architecture hyperparameters (keyword arguments of build() in
    # <architecture>/model.py; see python main.py --list). Empty = paper values.
    # Examples: EEGNet {"F1": 8, "D": 2, "dropout": 0.25}
    #           CNN-LSTM {"hidden": 768, "dropout": 0.5}  TangentSpace {"C": 1.0}
    "model": {},
}


def parse_value(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text            # plain string, e.g. data.task=lrfr


def apply_overrides(settings, a):
    s = copy.deepcopy(settings)
    if a.arch and a.arch.lower() != str(s.get("architecture", "")).lower():
        if s.get("model"):
            print(f"note: architecture changed to {a.arch}; model settings {s['model']} dropped")
        s["architecture"], s["model"] = a.arch, {}
    for key in ("experiment", "name", "folds"):
        if getattr(a, key) is not None:
            s[key] = getattr(a, key)
    if a.task:
        s.setdefault("data", {})["task"] = a.task
    if a.epochs is not None:
        s.setdefault("train", {})["epochs"] = a.epochs
    for item in a.set or []:
        key, _, value = item.partition("=")
        if not _:
            raise SystemExit(f"--set needs key=value, got {item!r}")
        section, _, sub = key.partition(".")
        if sub:
            s.setdefault(section, {})[sub] = parse_value(value)
        else:
            s[section] = parse_value(value)
    return s


def list_architectures():
    from eegpipe import architectures
    from eegpipe.config import resolve
    for name in architectures.available():
        arch = architectures.load(name)
        cfg = resolve({"architecture": name}, arch)
        print(f"\n{name}  ({arch.KIND})")
        print(f"  model: {cfg['model']}")
        if arch.DEFAULTS.get("data"):
            print(f"  data:  {arch.DEFAULTS['data']}")
        if arch.KIND == "torch":
            t = cfg["train"]
            print(f"  train: " + ", ".join(f"{k} {t[k]}" for k in
                  ("batch_size", "lr", "optimizer", "weight_decay", "amp", "grad_clip")))
        print(f"  reference: {arch.REFERENCES[0][:110]}...")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", help="architecture folder name")
    p.add_argument("--experiment", choices=["cv", "final", "cv+final"])
    p.add_argument("--name", help="experiment name (result folder)")
    p.add_argument("--task", choices=["lr", "lrf", "lrfr"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--folds", type=int)
    p.add_argument("--set", nargs="+", metavar="KEY=VALUE",
                   help="any setting, e.g. train.lr=1e-4 data.band=None model.dropout=0.3")
    p.add_argument("--config", help="start from a saved config.json instead of SETTINGS")
    p.add_argument("--list", action="store_true", help="show architectures and their defaults")
    p.add_argument("--build-data", nargs="?", const="physionet_dataset", metavar="FOLDER",
                   help="build data/ from the raw PhysioNet files (default folder physionet_dataset/)")
    p.add_argument("--report", action="store_true",
                   help="collect every finished run into report/ (tables, per-class scores)")
    a = p.parse_args()

    if a.list:
        return list_architectures()
    if a.build_data:
        from eegpipe.build_data import build
        return build(a.build_data)
    if a.report:
        from eegpipe.report import build
        return build()
    base = SETTINGS
    if a.config:
        base = json.loads(open(a.config).read())
        base.pop("references", None)
    from eegpipe.experiment import run
    run(apply_overrides(base, a))


if __name__ == "__main__":
    main()
