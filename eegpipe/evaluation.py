"""Subject-grouped cross-validation and result files.

Test subjects are never seen in training (like a new Emotiv user). Euclidean
alignment is applied per subject before the split; it uses no labels.
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold

from . import spatial, training


def metrics(y_true, y_pred):
    return {"f1_macro": f1_score(y_true, y_pred, average="macro"),
            "bal_acc": balanced_accuracy_score(y_true, y_pred),
            "acc": float(np.mean(y_true == y_pred)),
            "kappa": cohen_kappa_score(y_true, y_pred)}


def fit_input(ds_X, y, groups, n_bands, csp_filters, tc):
    """Per-band CSP fitted on the training subjects minus the validation subjects
    (the same subjects training.fit holds out), or None without csp_filters."""
    if not csp_filters:
        return None
    va = training.split_validation(groups, tc.val_fraction, tc.seed)
    return spatial.BandCSP(n_bands, csp_filters).fit(ds_X[~va], y[~va])


def cross_validate(build, ds, tc, n_folds=5, log=print, kind="torch", csp_filters=None):
    """Returns (fold table, per-trial predictions, confusion matrix in %, training history)."""
    n_classes = len(ds.classes)
    pred = np.full(len(ds.y), -1)
    fold_of = np.full(len(ds.y), -1)
    folds, histories = [], []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_folds).split(ds.X, ds.y, ds.subject)):
        t0 = time.time()
        log(f"  fold {fold + 1}/{n_folds}: {len(np.unique(ds.subject[tr]))} train subjects, "
            f"{len(np.unique(ds.subject[te]))} test subjects")
        Xtr, Xte = ds.X[tr], ds.X[te]
        transform = fit_input(Xtr, ds.y[tr], ds.subject[tr], ds.n_bands, csp_filters, tc)
        if transform is not None:
            Xtr, Xte = transform.transform(Xtr), transform.transform(Xte)
        model, history = training.train(kind, build, Xtr, ds.y[tr], ds.subject[tr],
                                        n_classes, tc, log)
        histories += [{"fold": fold, **h} for h in history]
        pred[te] = training.predict_scores(kind, model, Xte, tc).argmax(1)
        fold_of[te] = fold
        m = metrics(ds.y[te], pred[te])
        best = max(history, key=lambda h: h["val_f1"])
        folds.append({"fold": fold, "n_test_subjects": len(np.unique(ds.subject[te])),
                      "n_test_trials": len(te), **m, "best_epoch": best["epoch"],
                      "best_val_f1": best["val_f1"], "minutes": (time.time() - t0) / 60})
        log(f"  fold {fold + 1}: test F1 {m['f1_macro']:.3f}, balanced accuracy {m['bal_acc']:.3f}")
    trials = pd.DataFrame({"fold": fold_of, "subject": ds.subject, "run": ds.run,
                           "y_true": ds.y, "y_pred": pred})
    cm = 100 * confusion_matrix(ds.y, pred, normalize="true")
    return pd.DataFrame(folds), trials, cm, pd.DataFrame(histories)


def per_class_table(trials, classes):
    """Precision, recall and F1 per class, pooled over all test trials (every
    trial is predicted exactly once across the folds)."""
    p, r, f, n = precision_recall_fscore_support(trials.y_true, trials.y_pred,
                                                 labels=range(len(classes)), zero_division=0)
    return pd.DataFrame({"class": classes, "precision": 100 * p, "recall": 100 * r,
                         "f1": 100 * f, "trials": n})


def summary_text(cfg, folds, trials, cm, classes, n_params=None, kind="torch"):
    per_subject = trials.groupby("subject").apply(
        lambda t: f1_score(t.y_true, t.y_pred, average="macro"), include_groups=False)
    chance = 100 / len(classes)
    d, t = cfg["data"], cfg["train"]
    model = ", ".join(f"{k} {v}" for k, v in cfg["model"].items()) or "defaults"
    lines = [
        f"{cfg['architecture']} | {cfg['name']}",
        f"task {d['task']} ({', '.join(classes)}), channels {d['channels']}, "
        f"window {d['tmin']}-{d['tmax']} s, "
        + (f"filter bank {d['filter_bank']}" if d.get("filter_bank") else f"band {d['band']}")
        + (f", CSP {d['csp_filters']} virtual channels per band" if d.get("csp_filters") else "")
        + f", alignment {d['align']}",
    ]
    if kind == "torch":
        lines.append(f"epochs {t['epochs']}, batch {t['batch_size']}, lr {t['lr']}, "
                     f"optimizer {t['optimizer']}, parameters {n_params:,}")
    lines += [
        f"model: {model}",
        "",
        f"macro F1           {100 * folds.f1_macro.mean():.1f} +- {100 * folds.f1_macro.std():.1f} %"
        f"   (chance about {chance:.1f} %, {len(folds)} folds by subject)",
        f"balanced accuracy  {100 * folds.bal_acc.mean():.1f} +- {100 * folds.bal_acc.std():.1f} %",
        f"accuracy           {100 * folds.acc.mean():.1f} %",
        f"kappa              {folds.kappa.mean():.3f}",
        f"per subject F1     median {100 * per_subject.median():.1f} %, "
        f"middle half {100 * per_subject.quantile(.25):.1f}-{100 * per_subject.quantile(.75):.1f} %",
        "",
        "folds:",
        folds.round(3).to_string(index=False),
        "",
        "per class (%, pooled over all test trials):",
        per_class_table(trials, classes).round(1).to_string(index=False),
        "",
        "confusion matrix (% of true class, rows = true, columns = predicted):",
        pd.DataFrame(cm.round(1), index=classes, columns=classes).to_string(),
    ]
    return "\n".join(lines) + "\n"
