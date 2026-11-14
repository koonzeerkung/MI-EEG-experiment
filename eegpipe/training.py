"""Training shared by all architectures: PyTorch loop (KIND "torch") and
scikit-learn fit (KIND "sklearn"). Entry points: train() and predict_scores().

- validation = a share of the TRAINING subjects (never the test subjects)
- performance during training = macro F1 on the validation subjects; the
  weights of the epoch with the best validation F1 are kept, and early
  stopping (if on) also watches F1
- models may return one prediction per trial [B, K] or one per sub-window
  [B, S, K]; for the latter the loss is computed on every sub-window (label
  repeated) and the trial prediction is the mean of the sub-window logits
- optional early stopping, class weights, gradient clipping and mixed
  precision (float16 with loss scaling, or bfloat16); batches with a
  non-finite loss are skipped and counted
"""
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn


def set_deterministic(seed):
    """Same settings -> same result: seed every random generator and allow only
    deterministic GPU algorithms (an operation without one raises an error
    instead of silently giving different numbers). CUBLAS_WORKSPACE_CONFIG is
    also set in eegpipe/__init__.py, because it must exist before CUDA starts."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                     # CPU and every GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def split_validation(groups, fraction, seed):
    """Boolean mask: True for trials of the validation subjects."""
    subs = np.unique(groups)
    n_val = max(1, int(round(len(subs) * fraction)))
    val = np.random.default_rng(seed).choice(subs, n_val, replace=False)
    return np.isin(groups, val)


def _trial_logits(out):
    return out.mean(dim=1) if out.dim() == 3 else out


def _loss(out, y, loss_fn):
    if out.dim() == 3:   # [B, S, K]: every sub-window gets the trial label
        B, S, K = out.shape
        return loss_fn(out.reshape(B * S, K), y.repeat_interleave(S))
    return loss_fn(out, y)


@torch.no_grad()
def predict_logits(model, X, batch_size=256, dev=None):
    dev = dev or device()
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=dev)
        outs.append(_trial_logits(model(xb)).float().cpu())
    return torch.cat(outs).numpy()


def fit(build, X, y, groups, n_classes, tc, log=print):
    """Train a new model from build() on X/y. Returns (model, history list)."""
    dev = device()
    set_deterministic(tc.seed)
    va = split_validation(groups, tc.val_fraction, tc.seed)
    Xtr = torch.as_tensor(X[~va], dtype=torch.float32, device=dev)
    ytr = torch.as_tensor(y[~va], dtype=torch.long, device=dev)
    Xva, yva = X[va], y[va]

    model = build().to(dev)
    opt_cls = torch.optim.AdamW if tc.optimizer == "adamw" else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    weight = None
    if tc.class_weights:
        counts = np.bincount(y[~va], minlength=n_classes)
        weight = torch.tensor(len(ytr) / (n_classes * np.maximum(counts, 1)),
                              dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    use_amp = tc.amp and dev == "cuda"
    amp_dtype = torch.bfloat16 if tc.amp_dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(1, tc.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(ytr), device=dev)
        total, n_seen, n_bad = 0.0, 0, 0
        for i in range(0, len(perm), tc.batch_size):
            b = perm[i:i + tc.batch_size]
            if len(b) < 2:          # BatchNorm needs more than one sample
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss = _loss(model(Xtr[b]), ytr[b], loss_fn)
            if not torch.isfinite(loss):    # overflow: skip the batch, never update with NaN
                n_bad += 1
                continue
            scaler.scale(loss).backward()
            if tc.grad_clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            scaler.step(opt)
            scaler.update()
            if hasattr(model, "apply_constraints"):
                model.apply_constraints()
            total += loss.item() * len(b)
            n_seen += len(b)
        val_pred = predict_logits(model, Xva, batch_size=4 * tc.batch_size, dev=dev).argmax(1)
        val_f1 = f1_score(yva, val_pred, average="macro")
        train_loss = total / n_seen if n_seen else float("nan")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_f1": val_f1,
                        "val_bal_acc": balanced_accuracy_score(yva, val_pred),
                        "skipped_batches": n_bad, "seconds": time.time() - t0})
        log(f"    epoch {epoch:3d}  loss {train_loss:.4f}  val F1 {val_f1:.3f}"
            f"  val bal acc {history[-1]['val_bal_acc']:.3f}  ({time.time() - t0:.1f} s)"
            + (f"  {n_bad} non-finite batches skipped" if n_bad else ""))
        if val_f1 > best:
            best, wait = val_f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if tc.patience and wait >= tc.patience:
                log(f"    early stop at epoch {epoch}")
                break
    model.load_state_dict(best_state)
    return model, history


def fit_sklearn(build, X, y, groups, tc, log=print):
    """Classic model: fit without the validation subjects to report validation F1
    (same measure as the deep models), then refit on all training subjects -
    nothing is selected on the validation subjects, so they need not stay out."""
    t0 = time.time()
    random.seed(tc.seed)
    np.random.seed(tc.seed)
    va = split_validation(groups, tc.val_fraction, tc.seed)
    val_pred = build().fit(X[~va], y[~va]).predict(X[va])
    model = build().fit(X, y)
    h = {"epoch": 1, "train_loss": float("nan"),
         "val_f1": f1_score(y[va], val_pred, average="macro"),
         "val_bal_acc": balanced_accuracy_score(y[va], val_pred),
         "skipped_batches": 0, "seconds": time.time() - t0}
    log(f"    val F1 {h['val_f1']:.3f}  val bal acc {h['val_bal_acc']:.3f}  ({h['seconds']:.1f} s)")
    return model, [h]


def train(kind, build, X, y, groups, n_classes, tc, log=print):
    """Train a new model from build(). Returns (model, history list)."""
    if kind == "sklearn":
        return fit_sklearn(build, X, y, groups, tc, log)
    return fit(build, X, y, groups, n_classes, tc, log)


def predict_scores(kind, model, X, tc):
    """Class scores [trials, classes]; the prediction is their argmax."""
    if kind == "sklearn":
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        s = model.decision_function(X)
        return np.stack([-s, s], axis=1) if s.ndim == 1 else s
    return predict_logits(model, X, batch_size=4 * tc.batch_size)
