"""
step2c_save_pooled.py -- save the mean-pooled embeddings of every swept layer, so that
SHAP (step4) and the SHAP-acoustic mapping (step5) can run locally, without the ~30 GB hidden-state
cache. The pooling is exactly the one used for training in step2_train_cv.py (same functions).

    python step2c_save_pooled.py --model wavlm-base --task ddk

Output: <BASE_DIR>/pooled/<task>/<model>.npz
    L<layer> : (N*R, D) float32, rows ordered (speaker, repetition) as in the cache
    pids (N,), y (N,), n_reps, layers
Size: N*R x D x n_layers x 4 bytes (vowel, 1024-d, 7 layers: ~8.6 MB).
"""
import argparse

import numpy as np

from common import BASE_DIR, CACHE_DIR, MODELS, TASKS, get_sweep_layers
from step2_train_cv import pool, valid_lengths

POOLED_DIR = BASE_DIR / 'pooled'


def main(model_key, task):
    out, pids, y, R = {}, None, None, None
    layers = get_sweep_layers(model_key)
    for layer in layers:
        p = CACHE_DIR / task / model_key / f'layer_{layer:03d}'
        X = np.load(p / 'X.npy', mmap_mode='r')
        y_l = np.load(p / 'y.npy')
        pids_l = [str(s) for s in np.load(p / 'pids.npy', allow_pickle=True).tolist()]
        if pids is None:
            pids, y, R = pids_l, y_l, X.shape[1]
        assert pids_l == pids and np.array_equal(y_l, y), f'layer {layer}: speaker order differs'
        rows, _ = pool(X, valid_lengths(X, model_key, task, pids))
        out[f'L{layer}'] = rows.astype(np.float32)
        print(f'layer {layer}: {rows.shape}', flush=True)
    dst = POOLED_DIR / task
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / f'{model_key}.npz', pids=np.array(pids, dtype=object), y=y,
                        n_reps=R, layers=np.array(layers), **out)
    print(f'saved {dst / (model_key + ".npz")}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--task', required=True, choices=list(TASKS))
    a = ap.parse_args()
    main(a.model, a.task)
