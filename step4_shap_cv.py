"""
step4_shap_cv.py -- out-of-fold SHAP values for the configurations that were actually evaluated
(Section 3.2 of the article).

    python step4_shap_cv.py --task vowel_a                       # selected SFM + baseline
    python step4_shap_cv.py --task ddk --configs selected --kernel-bg 50

Protocol
  * For every outer fold f (repeat 0), the configuration chosen on the inner folds of f
    (oof_selected_<task>.csv, written by step3_stats.py) is re-fitted on the 90 training speakers of
    f with the same template and seed as in step2, and its predictions are checked against the
    stored out-of-fold predictions (repro_max_abs_diff ~ 0 => the explained model IS the evaluated
    model). SHAP is then computed for the 10 TEST speakers of f only, and the 10 folds together
    explain all 100 speakers out of sample.
  * Recording-level SHAP values are averaged per speaker (the evaluated speaker score is the mean
    of recording-level probabilities), instead of explaining f(mean of x).
  * Configurations
      selected : SFM_selected -- model, classifier and layer can change from fold to fold;
      baseline : baseline_taskspecific_selected (acoustic features explained directly).
  * Explainers and output space (shares are normalised per model and fold in step5, so the units
    cancel, but they are reported):
      SVM_Linear : exact linear SHAP, phi_j = w_j (x_j - mean_train x_j)   decision function
      SVM_RBF    : KernelSHAP, k-means background (--kernel-bg, default 50 centroids of the training
                   rows), nsamples = --kernel-nsamples (default 2*D + 2048), no L1 selection
                                                                           decision function
      XGBoost    : TreeSHAP                                                log-odds
      RF         : TreeSHAP (scikit-learn forest, the evaluated one)       probability of PD
    Pipelines (baseline: imputer + scaler) are explained on the transformed inputs; every column
    keeps its identity, so attributions remain per acoustic feature.

Inputs : results_cv/<task>/oof_selected_<task>.csv, results_cv/folds_<task>.npz,
         pooled/<task>/<model>.npz (step2c_save_pooled.py), cache_baseline_task/<task>/ (baseline)
Output : results_cv/<task>/shap/phi_<config>.npz  (phi_f<k>: (10, D) speaker-level SHAP values,
         spk_f<k>: pids) and phi_<config>.json (per fold: model, classifier, layer, explainer,
         output space, additivity and reproduction errors)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from common import BASE_DIR, SEED, TASKS
from common_cv import CV_DIR, speaker_proba
import step2_baseline_cv
import step2_train_cv

POOLED_DIR = BASE_DIR / 'pooled'
CLASSIFIERS = ['SVM_RBF', 'SVM_Linear', 'XGBoost', 'RF']
SPACE = {'SVM_Linear': 'decision function', 'SVM_RBF': 'decision function',
         'XGBoost': 'log-odds', 'RF': 'probability'}
METHOD = {'SVM_Linear': 'exact linear SHAP', 'SVM_RBF': 'KernelSHAP', 'XGBoost': 'TreeSHAP',
          'RF': 'TreeSHAP'}


# --------------------------------------------------------------------------- data
class Data:
    def __init__(self, task):
        self.task = task
        d = np.load(CV_DIR / f'folds_{task}.npz', allow_pickle=True)
        self.pids = [str(p) for p in d['pids']]
        self.y = d['y']
        self.fold_id = d['fold_id'][0]
        self._cache = {}

    def rows(self, src_model, layer):
        """(X_rows, rep_idx, feature_names, template_dict)"""
        key = (src_model, layer)
        if key in self._cache:
            return self._cache[key]
        if src_model.startswith('baseline_'):
            assert src_model == 'baseline_taskspecific', f'{src_model}: only the task-specific ' \
                'baseline is explained (acoustic features directly)'
            p = BASE_DIR / 'cache_baseline_task' / self.task
            X = np.load(p / 'X.npy').astype(np.float32)
            pids = [str(s) for s in np.load(p / 'pids.npy', allow_pickle=True).tolist()]
            names = [str(n) for n in np.load(p / 'feature_names.npy', allow_pickle=True)]
            templates = step2_baseline_cv.make_classifiers()
        else:
            z = np.load(POOLED_DIR / self.task / f'{src_model}.npz', allow_pickle=True)
            pids = [str(s) for s in z['pids']]
            R = int(z['n_reps'])
            X = z[f'L{layer}'].reshape(len(pids), R, -1)
            names = [f'dim_{i}' for i in range(X.shape[2])]
            meta = json.load(open(CV_DIR / self.task / f'meta_{src_model}.json'))
            assert meta['pooling'] == 'valid'
            templates = step2_train_cv.make_classifiers(scale=bool(meta.get('scale', False)))
        assert pids == self.pids, f'{src_model}: speaker order differs from the folds file'
        N, R, D = X.shape
        out = (X.reshape(N * R, D), np.repeat(np.arange(N), R), names, templates)
        self._cache[key] = out
        return out


# --------------------------------------------------------------------------- SHAP
def split_pipeline(clf):
    if isinstance(clf, Pipeline):
        return Pipeline(clf.steps[:-1]), clf.steps[-1][1]
    return None, clf


def explain(cname, est, Xt_tr, Xt_te, kernel_bg, kernel_nsamples):
    """Return (phi (n_te, D), base, f(x_te)) in the classifier's output space."""
    if cname == 'SVM_Linear':
        w = est.coef_.ravel()
        mu = Xt_tr.mean(0)
        phi = (Xt_te - mu) * w[None, :]
        return phi, float(w @ mu + est.intercept_[0]), est.decision_function(Xt_te)
    if cname == 'SVM_RBF':
        np.random.seed(SEED)
        bg = shap.kmeans(Xt_tr, min(kernel_bg, len(Xt_tr)))
        ex = shap.KernelExplainer(est.decision_function, bg)
        ns = kernel_nsamples or 2 * Xt_te.shape[1] + 2048
        phi = np.asarray(ex.shap_values(Xt_te, nsamples=ns, l1_reg=False, silent=True))
        return phi, float(np.ravel(ex.expected_value)[0]), est.decision_function(Xt_te)
    ex = shap.TreeExplainer(est)
    phi = ex.shap_values(Xt_te)
    if isinstance(phi, list):
        phi = phi[1]
    phi = np.asarray(phi)
    if phi.ndim == 3:
        phi = phi[:, :, 1]
    base = float(np.ravel(ex.expected_value)[-1])
    if cname == 'RF':
        return phi, base, est.predict_proba(Xt_te)[:, 1]
    return phi, base, est.predict(Xt_te, output_margin=True)


def run_config(data, oof, cfg_name, model, classifier, kernel_bg, kernel_nsamples):
    sel = oof[(oof.model == model) & (oof.classifier == classifier) & (oof.rule == 'cvf1_cov')
              & (oof.repeat == 0)]
    assert len(sel) == len(data.pids), f'{cfg_name}: expected {len(data.pids)} OOF rows, got {len(sel)}'
    arrays, meta = {}, []
    for f in sorted(sel.fold.unique()):
        g = sel[sel.fold == f]
        (src_model,), (cname,), (layer,) = g.src_model.unique(), g.src_classifier.unique(), g.layer.unique()
        te = np.array([data.pids.index(p) for p in g.pid])
        assert set(te) == set(np.where(data.fold_id == f)[0]), f'fold {f}: speakers differ from folds file'
        tr = np.where(data.fold_id != f)[0]
        X, rep_idx, names, templates = data.rows(src_model, int(layer))
        y = data.y
        t0 = time.time()
        m_tr = np.isin(rep_idx, tr)
        clf = clone(templates[cname]).fit(X[m_tr], y[rep_idx[m_tr]])
        p_refit = speaker_proba(clf, X, rep_idx, te)
        repro = float(np.max(np.abs(p_refit - g.proba.to_numpy())))
        # XGBoost 'hist' with > 256 training rows (vowel: 3 repetitions) uses a quantile sketch whose
        # cut points differ between platforms (Kaggle vs local; not the xgboost version or thread
        # count). The refitted model is then explained; its predictions are stored for the record.
        arrays[f'refit_proba_f{f}'] = p_refit.astype(np.float64)
        arrays[f'stored_proba_f{f}'] = g.proba.to_numpy().astype(np.float64)
        pre, est = split_pipeline(clf)
        Xt = pre.transform(X) if pre is not None else X
        m_te = np.isin(rep_idx, te)
        phi_rows, base, fx = explain(cname, est, Xt[m_tr], Xt[m_te], kernel_bg, kernel_nsamples)
        add_err = float(np.max(np.abs(phi_rows.sum(1) + base - np.asarray(fx))))
        r_te = rep_idx[m_te]
        phi = np.stack([phi_rows[r_te == s].mean(0) for s in te])          # speaker level
        arrays[f'phi_f{f}'] = phi.astype(np.float32)
        arrays[f'spk_f{f}'] = np.array([data.pids[s] for s in te], dtype=object)
        meta.append({'fold': int(f), 'src_model': src_model, 'classifier': cname,
                     'layer': int(layer), 'n_features': int(phi.shape[1]),
                     'feature_names': names if src_model.startswith('baseline_') else None,
                     'explainer': METHOD[cname], 'output_space': SPACE[cname],
                     'kernel_bg': kernel_bg if cname == 'SVM_RBF' else None,
                     'kernel_nsamples': (kernel_nsamples or 2 * phi.shape[1] + 2048)
                     if cname == 'SVM_RBF' else None,
                     'additivity_max_abs_err': add_err, 'repro_max_abs_diff': repro,
                     'seconds': round(time.time() - t0, 1)})
        flag = '' if repro < 1e-6 else '   <-- refit differs from the evaluated model (see refit_proba)'
        print(f'  {cfg_name} fold {f}: {src_model} L{layer} {cname:10s} '
              f'additivity {add_err:.2e}  repro {repro:.2e}  {meta[-1]["seconds"]} s{flag}', flush=True)
    out = CV_DIR / data.task / 'shap'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'phi_{cfg_name}.npz', **arrays)
    json.dump({'config': cfg_name, 'model': model, 'classifier': classifier, 'rule': 'cvf1_cov',
               'folds': meta}, open(out / f'phi_{cfg_name}.json', 'w'), indent=2)
    print(f'saved {out / ("phi_" + cfg_name + ".npz")}', flush=True)


def main(task, configs, kernel_bg, kernel_nsamples, skip_existing):
    data = Data(task)
    oof = pd.read_csv(CV_DIR / task / f'oof_selected_{task}.csv', dtype={'pid': str})
    todo = []
    if 'selected' in configs:
        todo.append(('SFM_selected', 'SFM_selected', 'selected'))
    if 'baseline' in configs:
        todo.append(('baseline_taskspecific_selected', 'baseline_taskspecific_selected', 'selected'))
    for cfg_name, model, clf in todo:
        if skip_existing and (CV_DIR / task / 'shap' / f'phi_{cfg_name}.npz').exists():
            print(f'skip {cfg_name}: already computed', flush=True)
            continue
        print(f'\n=== {task} / {cfg_name}', flush=True)
        run_config(data, oof, cfg_name, model, clf, kernel_bg, kernel_nsamples)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=list(TASKS))
    ap.add_argument('--configs', nargs='+', default=['selected', 'baseline'],
                    choices=['selected', 'baseline'])
    ap.add_argument('--kernel-bg', type=int, default=50)
    ap.add_argument('--kernel-nsamples', type=int, default=None)
    ap.add_argument('--skip-existing', action='store_true')
    a = ap.parse_args()
    main(a.task, a.configs, a.kernel_bg, a.kernel_nsamples, a.skip_existing)
