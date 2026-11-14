"""Run one experiment from its settings (called by main.py).

Every run writes <ARCH>/results/<name>/:
    config.json   resolved settings (repeat with: python main.py --config <this file>)
    log.txt       training log
and for cross-validation also
    summary.txt   macro F1, balanced accuracy, kappa, confusion matrix
    folds.csv     one row per fold          trials.csv   every test prediction
    history.csv   loss / validation F1 per epoch
and for a final model <ARCH>/checkpoints/<name>.pt|.joblib + <name>.json.
"""
import json
import time
from pathlib import Path

import numpy as np

from . import alignment, architectures, data, evaluation, training
from .config import DataConfig, TrainConfig, resolve


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg):
        print(msg, flush=True)
        self.f.write(msg + "\n")


def auto_name(cfg, kind):
    d = cfg["data"]
    if d.get("filter_bank"):
        fb = d["filter_bank"]
        band = f"fb{len(fb)}x{fb[0][0]:g}-{fb[-1][1]:g}Hz"
    else:
        band = "1-40Hz" if d["band"] is None else f"{d['band'][0]:g}-{d['band'][1]:g}Hz"
    name = f"{d['task']}_{d['channels']}_{band}_{d['tmin']:g}-{d['tmax']:g}s"
    if kind == "torch":
        name += f"_e{cfg['train']['epochs']}"
    if d.get("csp_filters"):
        name += f"_csp{d['csp_filters']}"
    if not d["align"]:
        name += "_noEA"
    if cfg["experiment"] == "final":
        name += "_final"
    return name


def unique_dir(path):
    """Never overwrite a finished run: add _2, _3, ... if the folder is used."""
    path, base, i = Path(path), Path(path), 2
    while path.exists() and any(path.iterdir()):
        path, i = base.with_name(f"{base.name}_{i}"), i + 1
    return path


def run(settings):
    arch = architectures.load(settings["architecture"])
    cfg = resolve(settings, arch)
    out = unique_dir(arch.FOLDER / "results" / (cfg["name"] or auto_name(cfg, arch.KIND)))
    out.mkdir(parents=True, exist_ok=True)
    cfg["name"] = out.name
    log = Tee(out / "log.txt")
    (out / "config.json").write_text(json.dumps({**cfg, "references": arch.REFERENCES}, indent=2))
    dc, tc = DataConfig(**cfg["data"]), TrainConfig(**cfg["train"])

    log(f"== {arch.NAME} | {cfg['name']} | {cfg['experiment']} | {time.strftime('%Y-%m-%d %H:%M')}"
        + (f" | device {training.device()}" if arch.KIND == "torch" else ""))
    ds = data.select(data.load_epochs(), dc)
    if dc.align:
        ds.X, _ = alignment.align_per_subject(ds.X, ds.subject, ds.n_bands)
    log(f"data: {len(ds.y)} trials, {len(np.unique(ds.subject))} subjects, "
        f"{len(ds.channels)} channels" + (f" ({ds.n_bands} bands)" if ds.n_bands > 1 else "")
        + f" x {ds.X.shape[2]} samples, classes {ds.classes}, "
        f"counts {np.bincount(ds.y).tolist()}")

    # with CSP input the model sees n_bands x csp_filters virtual channels
    n_in = ds.n_bands * dc.csp_filters if dc.csp_filters else len(ds.channels)

    def build():
        return arch.build(n_in, ds.X.shape[2], len(ds.classes), ds.sfreq, **cfg["model"])

    n_params = sum(p.numel() for p in build().parameters()) if arch.KIND == "torch" else None
    log(f"model: {cfg['model'] or 'defaults'}"
        + (f", {n_params:,} parameters" if n_params is not None else ""))

    folds = None
    if cfg["experiment"] in ("cv", "cv+final"):
        folds, trials, cm, history = evaluation.cross_validate(build, ds, tc, cfg["folds"], log,
                                                               arch.KIND, dc.csp_filters)
        folds.to_csv(out / "folds.csv", index=False)
        trials.to_csv(out / "trials.csv", index=False)
        history.to_csv(out / "history.csv", index=False)
        text = evaluation.summary_text(cfg, folds, trials, cm, ds.classes, n_params, arch.KIND)
        (out / "summary.txt").write_text(text)
        log("\n" + text)

    if cfg["experiment"] in ("final", "cv+final"):
        log("final model: training on all subjects")
        transform = evaluation.fit_input(ds.X, ds.y, ds.subject, ds.n_bands, dc.csp_filters, tc)
        X_all = ds.X if transform is None else transform.transform(ds.X)
        model, hist = training.train(arch.KIND, build, X_all, ds.y, ds.subject, len(ds.classes), tc, log)
        ck = arch.FOLDER / "checkpoints"
        ck.mkdir(exist_ok=True)
        if transform is not None:
            import joblib
            joblib.dump(transform, ck / f"{cfg['name']}.input.joblib")
        if arch.KIND == "torch":
            import torch
            weights = ck / f"{cfg['name']}.pt"
            torch.save(model.state_dict(), weights)
        else:
            import joblib
            weights = ck / f"{cfg['name']}.joblib"
            joblib.dump(model, weights)
        meta = {**cfg, "kind": arch.KIND, "weights": weights.name, "n_inputs": n_in,
                "input_transform": None if transform is None else f"{cfg['name']}.input.joblib",
                "classes": ds.classes,
                "channels": ds.channels, "sfreq": ds.sfreq, "n_times": int(ds.X.shape[2]),
                "n_subjects": int(len(np.unique(ds.subject))),
                "best_val_f1": float(max(h["val_f1"] for h in hist)),
                "cv_f1_macro_mean": None if folds is None else float(folds.f1_macro.mean()),
                "cv_bal_acc_mean": None if folds is None else float(folds.bal_acc.mean()),
                "live_use": "Emotiv uV at 128 Hz, EMOTIV_CHANNELS order -> eegpipe.preprocess "
                            "(CAR-14 + causal 1-40 Hz) -> keep `channels`, subtract their mean -> "
                            "causal `band` Butterworth order 4 (or every band of `filter_bank`, "
                            "stacked band-major on the channel axis) -> window tmin..tmax after the "
                            "cue -> multiply by the user's EA matrix (eegpipe.alignment.ea_matrix of "
                            "their calibration windows; one matrix per band with a filter bank) -> "
                            "input_transform (per-band CSP) if any -> model. "
                            "Load with eegpipe.experiment.load_final."}
        (ck / f"{cfg['name']}.json").write_text(json.dumps(meta, indent=2))
        log(f"saved {weights} and {ck / cfg['name']}.json")

    log(f"results: {out}")
    return out


def load_final(json_path):
    """Load a saved final model. Returns (model, meta). Predict with
    training.predict_scores(meta["kind"], model, X, TrainConfig(**meta["train"]))
    on X preprocessed as described in meta["live_use"]; if meta["transform"] is
    not None, apply X = meta["transform"].transform(X) first (per-band CSP)."""
    json_path = Path(json_path)
    meta = json.loads(json_path.read_text())
    arch = architectures.load(meta["architecture"])
    weights = json_path.with_name(meta["weights"])
    meta["transform"] = None
    if meta.get("input_transform"):
        import joblib
        meta["transform"] = joblib.load(json_path.with_name(meta["input_transform"]))
    if meta["kind"] == "sklearn":
        import joblib
        return joblib.load(weights), meta
    import torch
    model = arch.build(meta.get("n_inputs", len(meta["channels"])), meta["n_times"],
                       len(meta["classes"]), meta["sfreq"], **meta["model"])
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(training.device()).eval(), meta
