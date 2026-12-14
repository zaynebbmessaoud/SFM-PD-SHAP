"""
step2_train_cv.py -- revised protocol for ONE frozen SFM and ONE task: stratified 10-fold
speaker-level CV over the 100 speakers, all layers x 4 classifiers, inner 5-fold statistics.

    python step2_train_cv.py --model whisper-small --task vowel_a
    python step2_train_cv.py --model hubert-base --task ddk --repeats 5

Uses the hidden states cached by step1_extract.py (no re-extraction).

Pooling
  temporal mean of the hidden states of each recording, layer by layer
  (run step0_durations.py first).

Classifiers: scikit-learn only (no cuML), default settings, no tuning -- so that the models
evaluated here are exactly the models explained later by SHAP. --scale adds a StandardScaler
fitted on the training rows of each fold (off by default).

Outputs: results_cv/<task>/inner_<model>.csv, outer_pred_<model>.csv, meta_<model>.json
Layer selection is NOT done here: step3_stats.py applies the selection rule(s) to the inner
statistics, so the rule can be checked / changed without re-training.
"""
import argparse
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import CACHE_DIR, MODELS, SEED, TASKS, get_sweep_layers
from common_cv import CV_DIR, WHISPER_HOP, run_cv


def make_classifiers(scale=False):
    def wrap(est):
        return make_pipeline(StandardScaler(), est) if scale else est
    return {
        'SVM_RBF': wrap(SVC(kernel='rbf', probability=True, random_state=SEED)),
        'SVM_Linear': wrap(SVC(kernel='linear', probability=True, random_state=SEED)),
        'XGBoost': xgb.XGBClassifier(random_state=SEED, eval_metric='logloss', verbosity=0,
                                     tree_method='hist', n_jobs=-1),
        'RF': RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
    }


def valid_lengths(X, model_key, task, pids):
    """(N, R) number of frames to average for each recording."""
    N, R, T, _ = X.shape
    if MODELS[model_key]['kind'] == 'whisper':
        dur = pd.read_csv(CV_DIR / f'durations_{task}.csv', dtype={'pid': str})
        assert list(dur.pid.drop_duplicates()) == [str(p) for p in pids], \
            'durations file speaker order differs from the cache -- rerun step0_durations.py'
        assert len(dur) == N * R
        n = dur.n_samples.to_numpy().reshape(N, R)        # file order = cache order (pid, rep)
        return np.minimum(np.ceil(n / WHISPER_HOP).astype(int), T)
    nz = np.zeros((N, R), dtype=int)
    for i in range(N):
        for r in range(R):
            nz[i, r] = int(np.any(X[i, r] != 0, axis=1).sum())
    return nz


def pool(X, n_valid):
    """(N, R, T, D) -> (N*R, D) recording vectors (temporal mean)."""
    N, R, _, D = X.shape
    out = np.zeros((N * R, D), dtype=np.float32)
    for i in range(N):
        for r in range(R):
            out[i * R + r] = np.asarray(X[i, r, :max(n_valid[i, r], 1)], dtype=np.float32).mean(0)
    return out, np.repeat(np.arange(N), R)


def main(model_key, task, repeats, scale):
    layers = get_sweep_layers(model_key)
    last = MODELS[model_key]['n_layers'] - 1
    layer_rows, pids, y, info = {}, None, None, {}
    for layer in layers:
        p = CACHE_DIR / task / model_key / f'layer_{layer:03d}'
        X = np.load(p / 'X.npy', mmap_mode='r')
        y_l = np.load(p / 'y.npy')
        pids_l = np.load(p / 'pids.npy', allow_pickle=True).tolist()
        if pids is None:
            pids, y = pids_l, y_l
        assert pids_l == pids and np.array_equal(y_l, y), f'layer {layer}: speaker order differs'
        n_valid = valid_lengths(X, model_key, task, pids)
        layer_rows[layer] = pool(X, n_valid)
        info[layer] = {'T_cached': int(X.shape[2]), 'n_valid_min': int(n_valid.min()),
                       'n_valid_median': float(np.median(n_valid)),
                       'n_at_cap': int((n_valid >= X.shape[2]).sum())}
        print(f'layer {layer}: pooled {layer_rows[layer][0].shape}, frames used median '
              f'{info[layer]["n_valid_median"]:.0f} / {X.shape[2]} '
              f'({info[layer]["n_at_cap"]} recordings reach the cache length)', flush=True)
    name = model_key
    run_cv(task, name, layer_rows, y, pids, make_classifiers(scale), repeats,
           is_last=lambda l: l == last)
    json.dump({'model': model_key, 'task': task, 'pooling': 'valid', 'repeats': repeats,
               'scale': scale, 'hf_id': MODELS[model_key]['hf_id'], 'layers': info},
              open(CV_DIR / task / f'meta_{name}.json', 'w'), indent=2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--task', default='vowel_a', choices=list(TASKS))
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--scale', action='store_true')
    a = ap.parse_args()
    main(a.model, a.task, a.repeats, a.scale)
