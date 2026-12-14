"""
common_cv.py -- nested speaker-level evaluation protocol.

Protocol
  * outer : stratified 10-fold CV over the 100 SPEAKERS (rows of the cache are speakers, so every
            fold is speaker-disjoint; for vowel_a the 3 recordings of a speaker stay together).
            Optionally repeated R times (different seeds). Every speaker is tested once per repeat.
  * inner : stratified 5-fold CV over the 90 outer-training speakers -> cvF1 / CoV per layer.
  * the outer test fold is never used for any choice (layer, classifier, model).
  * speaker score = mean of recording-level probabilities, threshold 0.5.

The fold assignment is generated once per task and stored in results_cv/folds_<task>.npz, so the
SFM models, the handcrafted baseline and the duration-only baseline share IDENTICAL folds
(required for paired tests).
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import BASE_DIR, SEED

CV_DIR = BASE_DIR / 'results_cv'
N_OUTER = 10
N_INNER = 5
MAX_REPEATS = 10          # folds are generated for 10 repeats; scripts use the first --repeats
WHISPER_HOP = 320         # samples per Whisper encoder frame (16 kHz, 50 frames/s)


# --------------------------------------------------------------------------- folds
def get_outer_folds(task, pids, y):
    """Return fold_id array (MAX_REPEATS, N): fold_id[r, i] = outer test fold of speaker i in repeat r."""
    CV_DIR.mkdir(parents=True, exist_ok=True)
    path = CV_DIR / f'folds_{task}.npz'
    pids = [str(p) for p in pids]
    if path.exists():
        d = np.load(path, allow_pickle=True)
        assert [str(p) for p in d['pids']] == pids, \
            f'Speaker order differs from {path}: all scripts must use the same sorted speaker list.'
        assert np.array_equal(d['y'], y), f'Labels differ from {path}.'
        return d['fold_id']
    fold_id = np.full((MAX_REPEATS, len(y)), -1, dtype=int)
    for r in range(MAX_REPEATS):
        skf = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED + r)
        for f, (_, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            fold_id[r, te] = f
    np.savez(path, pids=np.array(pids, dtype=object), y=y, fold_id=fold_id)
    print(f'Outer folds saved -> {path}')
    return fold_id


def inner_folds(y_tr, repeat, fold):
    """Stratified 5-fold split of the outer-training speakers (indices relative to y_tr)."""
    skf = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED + 1000 * repeat + fold)
    return list(skf.split(np.zeros(len(y_tr)), y_tr))


# --------------------------------------------------------------------------- metrics
def metrics(y_true, proba):
    y_true = np.asarray(y_true); proba = np.asarray(proba, dtype=float)
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    two = len(np.unique(y_true)) == 2
    return {'ba': (sens + spec) / 2,
            'auc': roc_auc_score(y_true, proba) if two else np.nan,
            'f1': f1_score(y_true, pred, zero_division=0),
            'sensitivity': sens, 'specificity': spec,
            'mcc': matthews_corrcoef(y_true, pred) if two else np.nan,
            'single_class_pred': int(len(np.unique(pred)) == 1)}


def speaker_proba(clf, X_rows, rep_idx, speakers):
    p = np.asarray(clf.predict_proba(X_rows[np.isin(rep_idx, speakers)]))[:, 1]
    r = rep_idx[np.isin(rep_idx, speakers)]
    return np.array([p[r == s].mean() for s in speakers])


# --------------------------------------------------------------------------- CV engine
def run_cv(task, name, layer_rows, y, pids, templates, repeats, is_last=None):
    """
    layer_rows : {layer: (X_rows (n_rows, D), rep_idx (n_rows,))}, rep_idx = speaker index 0..N-1
    templates  : {clf_name: unfitted estimator}
    Writes results_cv/<task>/inner_<name>.csv and outer_pred_<name>.csv.
    The outer prediction of EVERY layer is stored; the layer choice is made later (step3) from the
    inner statistics only, so several selection rules can be compared without re-training.
    """
    fold_id = get_outer_folds(task, pids, y)
    out_dir = CV_DIR / task; out_dir.mkdir(parents=True, exist_ok=True)
    inner_rows, outer_rows = [], []
    for layer, (X, rep_idx) in layer_rows.items():
        for r in range(repeats):
            for f in range(N_OUTER):
                te = np.where(fold_id[r] == f)[0]
                tr = np.where(fold_id[r] != f)[0]
                folds = inner_folds(y[tr], r, f)
                tr_mask = np.isin(rep_idx, tr)
                for cname, tmpl in templates.items():
                    fm = []
                    for itr, ival in folds:
                        spk_tr, spk_val = tr[itr], tr[ival]
                        m = np.isin(rep_idx, spk_tr)
                        clf = clone(tmpl).fit(X[m], y[rep_idx[m]])
                        fm.append(metrics(y[spk_val], speaker_proba(clf, X, rep_idx, spk_val)))
                    f1s = np.array([x['f1'] for x in fm])
                    mu = f1s.mean()
                    inner_rows.append({
                        'model': name, 'repeat': r, 'fold': f, 'layer': layer,
                        'is_last_layer': int(is_last(layer)) if is_last else 0, 'classifier': cname,
                        'cv_f1_mean': mu, 'cv_f1_std': f1s.std(),                 # ddof=0
                        'cv_f1_se': f1s.std(ddof=1) / np.sqrt(len(f1s)),
                        'cv_cov_pct': 100 * f1s.std() / mu if mu > 1e-8 else np.inf,
                        'cv_ba_mean': np.mean([x['ba'] for x in fm]),
                        'cv_auc_mean': np.nanmean([x['auc'] for x in fm]),
                        'n_single_class_folds': sum(x['single_class_pred'] for x in fm)})
                    clf = clone(tmpl).fit(X[tr_mask], y[rep_idx[tr_mask]])
                    proba = speaker_proba(clf, X, rep_idx, te)
                    for s, p in zip(te, proba):
                        outer_rows.append({'model': name, 'repeat': r, 'fold': f, 'layer': layer,
                                           'classifier': cname, 'pid': pids[s], 'y': int(y[s]),
                                           'proba': float(p)})
        best = pd.DataFrame([x for x in inner_rows if x['layer'] == layer]).groupby('classifier').cv_f1_mean.mean()
        print(f'  {name} layer {layer}: mean inner cvF1 ' +
              '  '.join(f'{k}={v:.3f}' for k, v in best.items()), flush=True)
    pd.DataFrame(inner_rows).to_csv(out_dir / f'inner_{name}.csv', index=False)
    pd.DataFrame(outer_rows).to_csv(out_dir / f'outer_pred_{name}.csv', index=False)
    print(f'Saved -> {out_dir}/inner_{name}.csv, outer_pred_{name}.csv')


# --------------------------------------------------------------------------- layer selection
def select_row(g, rule, delta='se'):
    """
    g : inner statistics of the candidates for ONE (repeat, fold) -- one row per layer
        (or per model x classifier x layer for system-level selection).
    rule
      'cvf1'     : cvF1 only -- highest mean cvF1; ties -> first row (earliest layer).
      'cvf1_cov' : stability-aware rule (article) -- candidates = rows with cvF1 >= max cvF1 - delta
                   (delta = SE of the best row by default), then lowest CoV; ties -> higher cvF1,
                   then earlier layer.
      'last'     : last transformer layer (reference for the 'selected vs final layer' test).
    Returns the index label of the selected row.
    """
    g = g.sort_values('layer', kind='stable')
    if rule == 'cvf1':
        return g.cv_f1_mean.idxmax()                       # idxmax keeps the first maximum
    if rule == 'last':
        return g[g.is_last_layer == 1].index[0]
    if rule != 'cvf1_cov':
        raise ValueError(rule)
    best = g.loc[g.cv_f1_mean.idxmax()]
    d = best.cv_f1_se if delta == 'se' else float(delta)
    cand = g[g.cv_f1_mean >= best.cv_f1_mean - d - 1e-12]
    cand = cand.sort_values(['cv_cov_pct', 'cv_f1_mean', 'layer'], ascending=[True, False, True],
                            kind='stable')
    return cand.index[0]
