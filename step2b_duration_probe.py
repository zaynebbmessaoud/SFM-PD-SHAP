"""
step2b_duration_probe.py -- how much recording duration is linearly decodable from the pooled
embeddings. Evidence for / against a duration shortcut
(Appendix Table A2 of the article).

    python step2b_duration_probe.py --model hubert-large --task vowel_a

For every cached layer:
  * r2_logdur : cross-validated R^2 of a ridge regression predicting log(duration) from the
                pooled vector (5 speaker-grouped folds, alpha chosen by inner CV);
  * r_norm    : Pearson r between the L2 norm of the pooled vector and log(duration);
Output: results_cv/<task>/duration_probe_<model>.csv  (needs the hidden-state cache: run after
step1_extract.py, before the cache is deleted).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CACHE_DIR, MODELS, SR, get_sweep_layers
from common_cv import CV_DIR
from step2_train_cv import pool, valid_lengths


def probe(Xp, logdur, groups):
    pred = np.zeros_like(logdur)
    for tr, te in GroupKFold(5).split(Xp, logdur, groups):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
        pred[te] = m.fit(Xp[tr], logdur[tr]).predict(Xp[te])
    return r2_score(logdur, pred), pred


def main(model_key, task):
    dur = pd.read_csv(CV_DIR / f'durations_{task}.csv', dtype={'pid': str})
    rows = []
    for layer in get_sweep_layers(model_key):
        p = CACHE_DIR / task / model_key / f'layer_{layer:03d}'
        X = np.load(p / 'X.npy', mmap_mode='r')
        y = np.load(p / 'y.npy')
        pids = np.load(p / 'pids.npy', allow_pickle=True).tolist()
        N, R = X.shape[:2]
        assert list(dur.pid.drop_duplicates()) == [str(q) for q in pids] and len(dur) == N * R
        logdur = np.log(dur.n_samples.to_numpy() / SR)            # file order = cache order (pid, rep)
        Xp, groups = pool(X, valid_lengths(X, model_key, task, pids))
        r2, _ = probe(Xp, logdur, groups)
        rows.append({'model': model_key, 'task': task, 'layer': layer, 'pooling': 'valid',
                     'r2_logdur': r2,
                     'r_norm': pearsonr(np.linalg.norm(Xp, axis=1), logdur)[0]})
        print(f'layer {layer}: R2(log dur) = {r2:.3f}', flush=True)
    out = CV_DIR / task / f'duration_probe_{model_key}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'saved {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--task', default='vowel_a')
    a = ap.parse_args()
    main(a.model, a.task)
