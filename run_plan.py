"""Run the report experiment plan: every task x architecture x input type with
5-fold cross-validation grouped by subject, then collect the report.

    python run_plan.py                      run everything that is not done yet
    python run_plan.py --dry-run            show the plan and what is already done
    python run_plan.py --arch EEGNet        only part of the plan (--task works the same)
    python run_plan.py --no-report          skip the report at the end

A run counts as done when its result folder has a summary.txt, so the script
can be stopped (Ctrl+C) and started again: it continues with the missing runs.
A stopped run leaves a folder without summary.txt; the next start runs it again
in a new folder (<name>_2) and the report skips the unfinished one.
Each run is a separate `python main.py --config ...` process, so a crash or an
out-of-memory error only stops that run. Order: fast models first
(TangentSpace, EEGNet), CNN-BiLSTM last, its slow raw filter-bank input at the end.
The plan does not depend on SETTINGS in main.py; every setting is written out below.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ---- the plan ---------------------------------------------------------------
TASKS = ["lr", "lrf", "lrfr"]                 # 2, 3, 4 classes
ARCHITECTURES = ["TangentSpace", "EEGNet", "CNN-BiLSTM"]
FILTER_BANK = [[8, 12], [12, 16], [16, 20], [20, 24], [24, 28], [28, 32]]
INPUTS = {                                    # extra data settings per input type
    "electrodes": {},                                               # 10 channels, 8-30 Hz
    "filter bank": {"filter_bank": FILTER_BANK},                    # 6 bands x 10 = 60 channels
    "filter bank + CSP": {"filter_bank": FILTER_BANK, "csp_filters": 4},   # 6 x 4 = 24 virtual
}
BASE = {"experiment": "cv", "name": None, "folds": 5,
        "data": {"channels": "nofrontal", "band": [8, 30], "tmin": 0.5, "tmax": 4.0, "align": True},
        "train": {"epochs": 20}, "model": {}}
# slowest last: CNN-BiLSTM, and within it the 60-channel raw filter bank
INPUT_ORDER = {"CNN-BiLSTM": ["electrodes", "filter bank + CSP", "filter bank"]}


def plan():
    runs = []
    for arch in ARCHITECTURES:
        for inp in INPUT_ORDER.get(arch, list(INPUTS)):
            for task in TASKS:
                s = json.loads(json.dumps(BASE))
                s["architecture"] = arch
                s["data"].update(task=task, **json.loads(json.dumps(INPUTS[inp])))
                runs.append((arch, task, inp, s))
    return runs


def result_folder(settings):
    """(expected result folder, finished folder or None)."""
    from eegpipe import architectures
    from eegpipe.config import resolve
    from eegpipe.experiment import auto_name
    arch = architectures.load(settings["architecture"])
    name = auto_name(resolve(settings, arch), arch.KIND)
    results = arch.FOLDER / "results"
    done = [p for p in [results / name, *sorted(results.glob(name + "_[0-9]*"))]
            if (p / "summary.txt").exists()]
    return results / name, (done[0] if done else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="only show the plan and its status")
    p.add_argument("--arch", nargs="+", help="only these architectures")
    p.add_argument("--task", nargs="+", help="only these tasks")
    p.add_argument("--no-report", action="store_true", help="do not build report/ at the end")
    a = p.parse_args()

    runs = [r for r in plan()
            if (not a.arch or r[0].lower() in [x.lower() for x in a.arch])
            and (not a.task or r[1] in a.task)]
    status = [(r, *result_folder(r[3])) for r in runs]
    todo = [(r, folder) for r, folder, done in status if done is None]
    print(f"plan: {len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to run")
    for (arch, task, inp, _), folder, done in status:
        state = "done  " if done else "to run"
        print(f"  {state} {arch:12s} {task:5s} {inp:18s} {(done or folder).relative_to(ROOT)}")
    if a.dry_run:
        return

    failed = []
    log = open(ROOT / "run_plan.log", "a", buffering=1)
    log.write(f"\n== run_plan {time.strftime('%Y-%m-%d %H:%M')}: {len(todo)} runs\n")
    for i, ((arch, task, inp, settings), folder) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {arch} | {task} | {inp}", flush=True)
        t0 = time.time()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(settings, f)
        try:
            code = subprocess.run([sys.executable, str(ROOT / "main.py"), "--config", f.name],
                                  cwd=ROOT).returncode
        except KeyboardInterrupt:
            print("\nstopped; start run_plan.py again to continue")
            log.write(f"stopped during {arch} {task} {inp}\n")
            return
        finally:
            Path(f.name).unlink(missing_ok=True)
        minutes = (time.time() - t0) / 60
        ok = code == 0 and result_folder(settings)[1] is not None
        if not ok:
            failed.append(f"{arch} | {task} | {inp} (exit code {code})")
        msg = f"{'done' if ok else 'FAILED'} {arch} {task} {inp} in {minutes:.1f} min"
        print(msg, flush=True)
        log.write(msg + "\n")

    print(f"\nfinished: {len(todo) - len(failed)} of {len(todo)} runs ok")
    if failed:
        print("failed (see the log.txt in each result folder):\n  " + "\n  ".join(failed))
    if not a.no_report:
        from eegpipe.report import build
        build()


if __name__ == "__main__":
    main()
