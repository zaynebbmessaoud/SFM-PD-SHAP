"""
run_sfm_kaggle.py -- runs the whole SFM part of the protocol on Kaggle, one
(task, model) at a time, and deletes each hidden-state cache once it has been used, so the
/kaggle/working disk limit (~20 GB) is never reached (the full cache would be ~30 GB).

    python run_sfm_kaggle.py                       # 3 tasks x 9 models, resumable
    python run_sfm_kaggle.py --tasks ddk --models whisper-base     # smoke test
    python run_sfm_kaggle.py --keep-cache          # do not delete the caches
    python run_sfm_kaggle.py --tasks vowel_a --probe   # + duration probe (Appendix Table A2)
    python run_sfm_kaggle.py --tasks ddk --models wavlm-base --save-pooled
                                                   # only extract + save pooled embeddings (SHAP)

For each (task, model):
    1. step1_extract.py   (GPU if available)   -> cache/<task>/<model>/layer_XXX
    2. step2_train_cv.py  (CPU, scikit-learn)  -> results_cv/<task>/inner_<model>.csv, outer_pred_...
    3. delete cache/<task>/<model>
A (task, model) whose outer_pred_<model>.csv already exists is skipped, so the script can be
re-run after a time-out.

Required before the first run (done locally, uploaded with the code):
    results_cv/folds_<task>.npz      the 10 outer folds, SHARED with the local baselines
    results_cv/durations_<task>.csv  step0_durations.py (needed for pooling)
If they are missing, step0 is run here and the folds are created here; in that case run the
baselines on Kaggle too (step2_baseline_cv.py), so that every system uses the same folds.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import BASE_DIR, CACHE_DIR, MODELS, TASKS
from common_cv import CV_DIR

ORDER = ['whisper-base', 'hubert-base', 'wavlm-base', 'wav2vec2-base',
         'whisper-small', 'hubert-large', 'wavlm-large', 'wav2vec2-large', 'whisper-medium']


HERE = Path(__file__).resolve().parent          # works from /kaggle/input (read-only) too


def run(cmd):
    print('\n$', ' '.join(cmd), flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, str(HERE / cmd[0])] + cmd[1:], check=True)
    print(f'   done in {(time.time() - t0) / 60:.1f} min', flush=True)


def install_shared_files():
    """Copy the bundled folds_*.npz / durations_*.csv (made locally) into CV_DIR, never
    overwriting files already there."""
    src = HERE / 'results_cv'
    CV_DIR.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob('*')) if src.exists() else []:
        if f.suffix in ('.npz', '.csv') and not (CV_DIR / f.name).exists():
            shutil.copy(f, CV_DIR / f.name)
            print(f'installed {f.name} -> {CV_DIR}', flush=True)


def save_pooled(tasks, models, keep_cache):
    """Extraction + step2c only (no training): pooled/<task>/<model>.npz for SHAP (part 2)."""
    install_shared_files()
    for task in tasks:
        for model in models:
            if (BASE_DIR / 'pooled' / task / f'{model}.npz').exists():
                print(f'skip {task}/{model}: pooled file already present', flush=True)
                continue
            run(['step1_extract.py', '--model', model, '--task', task])
            run(['step2c_save_pooled.py', '--model', model, '--task', task])
            if not keep_cache:
                shutil.rmtree(CACHE_DIR / task / model, ignore_errors=True)
                print(f'   cache {task}/{model} deleted', flush=True)


def main(tasks, models, keep_cache, repeats, probe):
    install_shared_files()
    for task in tasks:
        if not (CV_DIR / f'durations_{task}.csv').exists():
            run(['step0_durations.py', '--task', task])
        if not (CV_DIR / f'folds_{task}.npz').exists():
            print(f'WARNING: {CV_DIR}/folds_{task}.npz not found -- folds will be created here; '
                  f'run the baselines with the same folds.', flush=True)
        for model in models:
            todo = not (CV_DIR / task / f'outer_pred_{model}.csv').exists()
            need_probe = probe and not (CV_DIR / task / f'duration_probe_{model}.csv').exists()
            if not todo and not need_probe:
                print(f'skip {task}/{model}: results already present', flush=True)
                continue
            run(['step1_extract.py', '--model', model, '--task', task])
            if need_probe:
                run(['step2b_duration_probe.py', '--model', model, '--task', task])
            if todo:
                run(['step2_train_cv.py', '--model', model, '--task', task, '--repeats', str(repeats)])
            if not keep_cache:
                shutil.rmtree(CACHE_DIR / task / model, ignore_errors=True)
                print(f'   cache {task}/{model} deleted', flush=True)
        print(f'\n=== {task}: all models done ===', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', nargs='+', default=list(TASKS), choices=list(TASKS))
    ap.add_argument('--models', nargs='+', default=ORDER, choices=list(MODELS))
    ap.add_argument('--keep-cache', action='store_true')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--probe', action='store_true',
                    help='also run step2b_duration_probe.py (duration decodable from embeddings)')
    ap.add_argument('--save-pooled', action='store_true',
                    help='only extract and save pooled embeddings (step2c), for SHAP')
    a = ap.parse_args()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    if a.save_pooled:
        save_pooled(a.tasks, a.models, a.keep_cache)
        sys.exit(0)
    main(a.tasks, a.models, a.keep_cache, a.repeats, a.probe)
