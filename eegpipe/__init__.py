"""Shared, modular pipeline for motor-imagery EEG on the 14 Emotiv EPOC X channels.

Entry point: main.py (settings: experiment, architecture, name, data, train, model).

Modules
    preprocess    Emotiv channels, common average, causal filters (offline = live)
    build_data    PhysioNet EDF -> data/epochs.npz + data/keep.npy (run once)
    data          load the epochs, select task, channels, band, time window
    alignment     Euclidean alignment (per-subject whitening, label-free)
    architectures find/load the architecture folders (<folder>/model.py)
    config        settings dataclasses and resolve() (defaults + overrides)
    training      PyTorch loop and scikit-learn fit, deterministic seeding
    evaluation    subject-grouped cross-validation, metrics, summary
    experiment    run one experiment, save results / checkpoints, load_final()

Model contract: see architectures.py.
"""
import os

# Deterministic cuBLAS (same settings -> same result); must be set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
