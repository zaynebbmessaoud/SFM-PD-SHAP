"""
step2_baseline_cv.py -- reference systems evaluated on the SAME outer/inner folds as the SFMs.

    python step2_baseline_cv.py --task vowel_a --features handcrafted   # 57/60/57 Praat+librosa features
    python step2_baseline_cv.py --task vowel_a --features taskspecific  # 55/56/57, step1_extract_baseline_task.py
    python step2_baseline_cv.py --task vowel_a --features duration      # duration-only reference

handcrafted : cache written by step1_extract_baseline.py (baseline notebook):
              <BASE_DIR>/cache_baseline/<task>/{X.npy (N, R, F), y.npy, pids.npy, feature_names.npy}
              Pipeline = median imputation + StandardScaler (SVMs) fitted inside each training fold,
              generic feature set (secondary baseline).
duration    : one feature per recording, log(duration in s), from results_cv/durations_<task>.csv
              (step0_durations.py). Same 4 classifiers, same aggregation per speaker.

Outputs: results_cv/<task>/inner_baseline_<features>.csv, outer_pred_baseline_<features>.csv
"""
import argparse

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import BASE_DIR, SEED, TASKS
from common_cv import CV_DIR, run_cv


def make_classifiers():
    def pipe(est, scale=True):
        steps = [('impute', SimpleImputer(strategy='median'))]
        if scale:
            steps.append(('scale', StandardScaler()))
        return Pipeline(steps + [('clf', est)])
    return {
        'SVM_RBF': pipe(SVC(kernel='rbf', probability=True, random_state=SEED)),
        'SVM_Linear': pipe(SVC(kernel='linear', probability=True, random_state=SEED)),
        'XGBoost': pipe(xgb.XGBClassifier(random_state=SEED, eval_metric='logloss', verbosity=0,
                                          tree_method='hist', n_jobs=-1), scale=False),
        'RF': pipe(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1), scale=False),
    }


def load_handcrafted(task, folder='cache_baseline'):
    p = BASE_DIR / folder / task
    X = np.load(p / 'X.npy').astype(np.float32)                 # (N, R, F)
    y = np.load(p / 'y.npy')
    pids = [str(s) for s in np.load(p / 'pids.npy', allow_pickle=True).tolist()]
    names = np.load(p / 'feature_names.npy', allow_pickle=True).tolist()
    print(f'handcrafted {task}: X {X.shape}, {len(names)} features')
    return X, y, pids


def load_duration(task):
    d = pd.read_csv(CV_DIR / f'durations_{task}.csv', dtype={'pid': str})
    pids = list(d.pid.drop_duplicates())
    R = TASKS[task]['n_reps']
    assert len(d) == len(pids) * R
    X = np.log(d.dur_s.to_numpy()).reshape(len(pids), R, 1).astype(np.float32)
    y = d.groupby('pid', sort=False).label.first().to_numpy()
    return X, y, pids


def main(task, features, repeats):
    if features == 'handcrafted':
        X, y, pids = load_handcrafted(task)
    elif features == 'taskspecific':
        X, y, pids = load_handcrafted(task, 'cache_baseline_task')
    else:
        X, y, pids = load_duration(task)
    N, R, F = X.shape
    rows = (X.reshape(N * R, F), np.repeat(np.arange(N), R))
    run_cv(task, f'baseline_{features}', {0: rows}, y, pids, make_classifiers(), repeats,
           is_last=lambda l: True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='vowel_a', choices=list(TASKS))
    ap.add_argument('--features', default='handcrafted',
                    choices=['handcrafted', 'taskspecific', 'duration'])
    ap.add_argument('--repeats', type=int, default=1)
    a = ap.parse_args()
    main(a.task, a.features, a.repeats)
