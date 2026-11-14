"""Collect every finished cross-validation run into report tables.

    python main.py --report

Reads <ARCHITECTURE>/results/<run>/{config.json, folds.csv, trials.csv} of every
architecture folder and writes report/:
    all_runs.csv    one row per run: task, architecture, input, macro F1 (mean and
                    standard deviation over the folds), balanced accuracy, kappa,
                    accuracy, and precision / recall / F1 of every class
    per_class.csv   one row per run and class (long format of the same numbers)
    report.txt      per task: overview table, per-class F1 / precision / recall
                    tables, and the confusion matrix of every run

Overall scores are mean +- standard deviation over the 5 test folds (each fold
= unseen subjects). Per-class scores are pooled over all test trials: every
trial is predicted exactly once, by the model of the fold that held its subject
out. Runs without folds.csv / trials.csv (still running, crashed, or final-only)
are listed as skipped.
"""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from . import architectures
from .data import TASKS
from .evaluation import per_class_table
from .experiment import auto_name

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
TASK_ORDER = ["lr", "lrf", "lrfr"]
ARCH_ORDER = ["TangentSpace", "FBCSP", "EEGNet", "CNN-LSTM", "CNN-BiLSTM"]
INPUT_ORDER = ["electrodes", "filter bank", "filter bank + CSP"]


def input_type(d):
    if d.get("filter_bank") and d.get("csp_filters"):
        return "filter bank + CSP"
    if d.get("filter_bank"):
        return "filter bank"
    return "electrodes"


def input_detail(d):
    if d.get("filter_bank"):
        fb = d["filter_bank"]
        text = f"{len(fb)} bands {fb[0][0]:g}-{fb[-1][1]:g} Hz"
        if d.get("csp_filters"):
            text += f", {d['csp_filters']} CSP filters per band"
    else:
        text = "1-40 Hz" if d.get("band") is None else f"{d['band'][0]:g}-{d['band'][1]:g} Hz"
    text += f", {d['channels']}, {d['tmin']:g}-{d['tmax']:g} s" + ("" if d["align"] else ", no EA")
    return text


def load_run(folder):
    cfg = json.loads((folder / "config.json").read_text())
    folds = pd.read_csv(folder / "folds.csv")
    trials = pd.read_csv(folder / "trials.csv")
    d = cfg["data"]
    classes = TASKS[d["task"]]
    kind = architectures.load(cfg["architecture"]).KIND
    # runs with the automatic name (or its _2, _3 copy) are the plain setting;
    # any other name marks a variant, e.g. FBCSP/results/all24_features
    expected = auto_name({**cfg, "experiment": "cv"}, kind)
    variant = "" if re.sub(r"_\d+$", "", folder.name) == expected else folder.name
    row = {"task": d["task"], "architecture": cfg["architecture"], "input": input_type(d),
           "variant": variant, "run": f"{folder.parent.parent.name}/results/{folder.name}",
           "input_detail": input_detail(d),
           "epochs": cfg["train"]["epochs"] if kind == "torch" else None,
           "n_trials": len(trials), "n_subjects": trials.subject.nunique(),
           "folds": len(folds),
           "f1_macro": 100 * folds.f1_macro.mean(), "f1_macro_std": 100 * folds.f1_macro.std(),
           "bal_acc": 100 * folds.bal_acc.mean(), "bal_acc_std": 100 * folds.bal_acc.std(),
           "acc": 100 * folds.acc.mean(), "kappa": folds.kappa.mean(),
           "chance": 100 / len(classes)}
    pc = per_class_table(trials, classes)
    for _, r in pc.iterrows():
        for m in ("precision", "recall", "f1"):
            row[f"{m}_{r['class']}"] = r[m]
    cm = 100 * confusion_matrix(trials.y_true, trials.y_pred, labels=range(len(classes)),
                                normalize="true")
    return row, pc.assign(run=row["run"]), cm, classes


def label(row):
    text = f"{row['architecture']} | {row['input']}"
    return text + (f" [{row['variant']}]" if row["variant"] else "")


def sort_key(row):
    arch = row["architecture"]
    return (TASK_ORDER.index(row["task"]) if row["task"] in TASK_ORDER else 99,
            ARCH_ORDER.index(arch) if arch in ARCH_ORDER else len(ARCH_ORDER), arch,
            INPUT_ORDER.index(row["input"]), row["variant"])


def collect(log=print):
    rows, per_class, cms, skipped = [], [], {}, []
    for name in architectures.available():
        for folder in sorted((architectures.folder(name) / "results").glob("*/")):
            if not all((folder / f).exists() for f in ("config.json", "folds.csv", "trials.csv")):
                skipped.append(f"{name}/results/{folder.name}")
                continue
            row, pc, cm, classes = load_run(folder)
            rows.append(row)
            per_class.append(pc)
            cms[row["run"]] = (cm, classes)
    rows.sort(key=sort_key)
    return rows, per_class, cms, skipped


def build(out_dir=OUT, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    rows, per_class, cms, skipped = collect(log)
    if not rows:
        log("no finished runs yet - run python run_plan.py (or main.py) first"
            + (f"; unfinished: {', '.join(skipped)}" if skipped else ""))
        return out_dir
    table = pd.DataFrame(rows)
    table.round(2).to_csv(out_dir / "all_runs.csv", index=False)
    pd.concat(per_class).round(2).to_csv(out_dir / "per_class.csv", index=False)

    lines = ["Cross-validation results (5 folds grouped by subject: every test subject is unseen).",
             "Macro F1, balanced accuracy, kappa: mean over folds (+- standard deviation).",
             "Per-class precision / recall / F1: pooled over all test trials.", ""]
    for task in [t for t in TASK_ORDER if t in set(table.task)] + \
            sorted(set(table.task) - set(TASK_ORDER)):
        t = table[table.task == task]
        classes = TASKS[task]
        lines += ["=" * 78, f"task {task}: {', '.join(classes)} (chance {100 / len(classes):.1f} %), "
                  f"{t.n_trials.iloc[0]} trials, {t.n_subjects.iloc[0]} subjects", "=" * 78, ""]
        overview = pd.DataFrame({
            "model | input": [label(r) for _, r in t.iterrows()],
            "macro F1": [f"{r.f1_macro:.1f} +- {r.f1_macro_std:.1f}" for _, r in t.iterrows()],
            "bal acc": [f"{r.bal_acc:.1f}" for _, r in t.iterrows()],
            "kappa": [f"{r.kappa:.3f}" for _, r in t.iterrows()]})
        lines += [overview.to_string(index=False), ""]
        for metric in ("f1", "precision", "recall"):
            per = pd.DataFrame({"model | input": [label(r) for _, r in t.iterrows()],
                                **{c: [f"{r[f'{metric}_{c}']:.1f}" for _, r in t.iterrows()]
                                   for c in classes}})
            lines += [f"per-class {metric} (%):", per.to_string(index=False), ""]
        lines += ["input details:"]
        lines += [f"  {label(r)}: {r.input_detail}" + (f", {r.epochs} epochs" if r.epochs else "")
                  + f"  ({r.run})" for _, r in t.iterrows()]
        lines += ["", "confusion matrices (% of true class, rows = true, columns = predicted):", ""]
        for _, r in t.iterrows():
            cm, cls = cms[r.run]
            lines += [f"  {label(r)}",
                      "    " + pd.DataFrame(cm.round(1), index=cls, columns=cls)
                      .to_string().replace("\n", "\n    "), ""]
    if skipped:
        lines += ["skipped (no folds.csv / trials.csv yet):"] + [f"  {s}" for s in skipped]
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
    log(f"{len(rows)} runs -> {out_dir}/report.txt, all_runs.csv, per_class.csv"
        + (f" ({len(skipped)} skipped)" if skipped else ""))
    return out_dir
