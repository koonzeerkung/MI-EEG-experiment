"""Find and load architectures: every top-level folder with a model.py is one.

A model.py provides
    REFERENCES   list of papers the architecture follows
    DEFAULTS     optional {"train": {...}, "data": {...}, "model": {...}} paper values
    KIND         "torch" (default) or "sklearn"
    build(n_channels, n_times, n_classes, sfreq, **hyperparameters)
        torch:   nn.Module; forward([batch, channels, samples]) -> logits
                 [batch, classes] or [batch, steps, classes] (averaged at test);
                 optional apply_constraints() called after every optimizer step
        sklearn: estimator with fit / predict_proba (or decision_function)
The keyword arguments of build() after the fixed four are the architecture's
hyperparameters; their defaults are the paper values.
"""
import importlib.util
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXED = ("n_channels", "n_times", "n_classes", "sfreq")


def available():
    return sorted(p.parent.name for p in ROOT.glob("*/model.py"))


def folder(name):
    for a in available():
        if a.lower() == str(name).lower():
            return ROOT / a
    raise ValueError(f"unknown architecture {name!r}; available: {', '.join(available())}")


def load(name):
    path = folder(name) / "model.py"
    mod_name = "arch_" + path.parent.name.replace("-", "_")
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod          # registered, so pickled models can be loaded again
    spec.loader.exec_module(mod)
    mod.NAME, mod.FOLDER = path.parent.name, path.parent
    mod.KIND = getattr(mod, "KIND", "torch")
    mod.DEFAULTS = getattr(mod, "DEFAULTS", {})
    return mod


def model_defaults(mod):
    """Hyperparameters of build() with their default values."""
    params = inspect.signature(mod.build).parameters
    return {k: p.default for k, p in params.items()
            if k not in FIXED and p.default is not inspect.Parameter.empty}
