"""
step3_stats.py -- layer selection, performance summary and paired tests for ONE task.

    python step3_stats.py --task vowel_a                 # delta = 1 SE (default)
    python step3_stats.py --task vowel_a --delta 0.02    # delta = 2 pp of cvF1

Reads every results_cv/<task>/inner_*.csv and outer_pred_*.csv written by step2_*_cv.py.

1. Layer selection (inner statistics only, per outer fold), three rules:
     cvf1_cov : stability-aware rule (article) -- cvF1 within delta of the best layer, then lowest CoV
     cvf1     : cvF1 only -- highest cvF1, earliest layer on ties (Appendix Table A3)
     last     : final transformer layer (reference)
   plus SYSTEM-level selection on the inner folds only: in each outer fold, the (model, classifier, layer) -- or, for the
   baselines, the classifier -- is chosen with the cvf1_cov rule.
2. Metrics at speaker level: per outer fold (mean +- SD over folds) and pooled over the 100
   speakers (one value per repeat); the 95 % Nadeau-Bengio CI of the fold mean is reported in the
   article (a speaker-level bootstrap CI is also written, for information only).
3. Paired tests (same speakers, same folds), Holm-corrected within each family:
     BA  : corrected resampled t-test (Nadeau & Bengio 2003) on fold-level BA
     AUC : DeLong test on the pooled out-of-fold probabilities (repeat 0)
     McNemar exact test on pooled speaker decisions (repeat 0), primary family only
Outputs (results_cv/<task>/): summary_<task>.csv, layer_freq_<task>.csv, tests_<task>.csv,
                              oof_selected_<task>.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, rankdata
from scipy.stats import t as student_t

from common_cv import CV_DIR, N_OUTER, metrics, select_row

N_BOOT = 2000
SEED = 42
FAMILY_PAIRS = [('wav2vec2-base', 'wav2vec2-large'), ('hubert-base', 'hubert-large'),
                ('wavlm-base', 'wavlm-large'), ('whisper-base', 'whisper-small'),
                ('whisper-small', 'whisper-medium')]      # small ~ SSL Base, medium ~ SSL Large
KEYS = ['model', 'classifier', 'rule']


# --------------------------------------------------------------------------- loading
def load(task):
    d = CV_DIR / task
    inner = pd.concat([pd.read_csv(f, dtype={'pid': str}) for f in sorted(d.glob('inner_*.csv'))],
                      ignore_index=True)
    outer = pd.concat([pd.read_csv(f, dtype={'pid': str}) for f in sorted(d.glob('outer_pred_*.csv'))],
                      ignore_index=True)
    return inner, outer


def is_sfm(name):
    return not name.startswith('baseline_')


# --------------------------------------------------------------------------- selection
def select_all(inner, delta):
    """One row per (model, classifier, rule, repeat, fold) -> chosen layer (+ chosen model/clf)."""
    sel = []
    for (m, c, r, f), g in inner.groupby(['model', 'classifier', 'repeat', 'fold']):
        rules = ['cvf1_cov', 'cvf1'] + (['last'] if is_sfm(m) else [])
        for rule in rules:
            row = g.loc[select_row(g, rule, delta)]
            sel.append({'model': m, 'classifier': c, 'rule': rule, 'repeat': r, 'fold': f,
                        'src_model': m, 'src_classifier': c, 'layer': int(row.layer)})
    # system level: SFMs (model x classifier x layer) and each baseline (classifier)
    systems = {'SFM_selected': inner[inner.model.map(is_sfm)]}
    for b in inner.model[inner.model.str.startswith('baseline_')].unique():
        systems[f'{b}_selected'] = inner[inner.model == b]
    for sname, pool in systems.items():
        for (r, f), g in pool.groupby(['repeat', 'fold']):
            row = g.loc[select_row(g, 'cvf1_cov', delta)]
            sel.append({'model': sname, 'classifier': 'selected', 'rule': 'cvf1_cov', 'repeat': r,
                        'fold': f, 'src_model': row.model, 'src_classifier': row.classifier,
                        'layer': int(row.layer)})
    return pd.DataFrame(sel)


def oof_predictions(sel, outer):
    o = outer.rename(columns={'model': 'src_model', 'classifier': 'src_classifier'})
    # several rules may pick the same layer, so left keys are not unique; right keys are unique per pid
    return sel.merge(o, on=['src_model', 'src_classifier', 'layer', 'repeat', 'fold'], how='left')


# --------------------------------------------------------------------------- statistics
def boot_ci(y, p, rng):
    """Percentile speaker-level bootstrap of BA (threshold 0.5) and AUC, vectorised.
    AUC = Mann-Whitney statistic on mid-ranks (identical to roc_auc_score, ties included)."""
    n = len(y)
    idx = rng.integers(0, n, (N_BOOT, n))
    yb, pb = y[idx].astype(bool), p[idx]
    n1 = yb.sum(1); n0 = n - n1
    ok = (n1 > 0) & (n0 > 0)
    yb, pb, n1, n0 = yb[ok], pb[ok], n1[ok], n0[ok]
    pred = pb >= 0.5
    ba = ((pred & yb).sum(1) / n1 + (~pred & ~yb).sum(1) / n0) / 2
    r = rankdata(pb, axis=1)
    auc = ((r * yb).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.percentile(ba, [2.5, 97.5]), np.percentile(auc, [2.5, 97.5])


def summarise(oof):
    rng = np.random.default_rng(SEED)
    fold = (oof.groupby(KEYS + ['repeat', 'fold'])
               .apply(lambda g: pd.Series(metrics(g.y.to_numpy(), g.proba.to_numpy())))
               .reset_index())
    rows = []
    for key, g in oof.groupby(KEYS):
        fm = fold.set_index(KEYS).loc[key]
        rec = dict(zip(KEYS, key))
        for k in METRICS:
            rec[f'{k}_fold_mean'] = fm[k].mean()
            rec[f'{k}_fold_sd'] = fm[k].std(ddof=1)
            rec[f'{k}_fold_ci_low'], rec[f'{k}_fold_ci_high'] = corrected_ci(fm[k].to_numpy(), k)
            rec[f'{k}_fold_cov_pct'] = cov_pct(fm[k].to_numpy())
        pooled, ci_ba, ci_auc = [], [], []
        for _, gr in g.groupby('repeat'):
            y, p = gr.y.to_numpy(), gr.proba.to_numpy()
            pooled.append(metrics(y, p))
            a, b = boot_ci(y, p, rng)
            ci_ba.append(a); ci_auc.append(b)
        rec['ba_pooled'] = np.mean([m['ba'] for m in pooled])
        rec['ba_ci_low'], rec['ba_ci_high'] = np.median(ci_ba, axis=0)
        rec['auc_pooled'] = np.mean([m['auc'] for m in pooled])
        rec['auc_ci_low'], rec['auc_ci_high'] = np.median(ci_auc, axis=0)
        rec['ba_pooled_sd_across_repeats'] = np.std([m['ba'] for m in pooled], ddof=1) \
            if len(pooled) > 1 else np.nan
        rec['n_speakers'] = g[g.repeat == g.repeat.min()].pid.nunique()
        rec['n_folds'] = len(fm)
        rows.append(rec)
    return pd.DataFrame(rows), fold


METRICS = ('ba', 'auc', 'f1', 'sensitivity', 'specificity', 'mcc')


def corrected_ci(v, metric, ratio=1 / (N_OUTER - 1), level=0.95):
    """95% CI of the mean over folds with the Nadeau & Bengio (2003) variance correction
    (training sets overlap across folds): mean +/- t_{J-1} * sqrt((1/J + n_test/n_train) * s^2).
    Clipped to the metric range."""
    v = np.asarray(v, dtype=float); v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    h = student_t.ppf(0.5 + level / 2, len(v) - 1) * np.sqrt((1 / len(v) + ratio) * v.var(ddof=1))
    lo, hi = (-1.0, 1.0) if metric == 'mcc' else (0.0, 1.0)
    return max(lo, v.mean() - h), min(hi, v.mean() + h)


def cov_pct(v):
    """Coefficient of variation as defined in the article: sigma / mu x 100 (sample SD).
    NaN when the mean is ~0 (CoV undefined)."""
    v = np.asarray(v, dtype=float); v = v[np.isfinite(v)]
    if len(v) < 2 or abs(v.mean()) < 1e-8:
        return np.nan
    return 100 * v.std(ddof=1) / v.mean()


def cross_classifier(summary):
    """Cross-classifier table (Table 4 of the article): for each system, the fold-mean BA of each of
    the 4 classifiers (rule cvf1_cov), their mean +/- SD and CoV(%) across classifiers."""
    s = summary[(summary.rule == 'cvf1_cov') & (summary.classifier != 'selected')]
    rows = []
    for m, g in s.groupby('model'):
        rec = {'model': m}
        for _, r in g.iterrows():
            rec[f'ba_{r.classifier}'] = r.ba_fold_mean
        v = g.ba_fold_mean.to_numpy()
        rec.update({'ba_mean_across_clf': v.mean(), 'ba_sd_across_clf': v.std(ddof=1),
                    'ba_cov_pct_across_clf': cov_pct(v)})
        rows.append(rec)
    return pd.DataFrame(rows).sort_values('ba_mean_across_clf', ascending=False)


def layer_profile(inner, outer):
    """Figures 1-2 of the article: per (model, classifier, layer), the inner cvF1 and CoV(%)
    (averaged over the outer folds) and the outer-fold BA of that layer (mean +/- SD), plus how
    often the layer was selected by the stability-aware rule."""
    inner = inner.replace([np.inf, -np.inf], np.nan)          # CoV undefined when cvF1 = 0
    inn = (inner.groupby(['model', 'classifier', 'layer'])
                .agg(cvf1=('cv_f1_mean', 'mean'), cvf1_cov_pct=('cv_cov_pct', 'mean'),
                     is_last_layer=('is_last_layer', 'max')).reset_index())
    fb = (outer.groupby(['model', 'classifier', 'layer', 'repeat', 'fold'])
               .apply(lambda g: metrics(g.y.to_numpy(), g.proba.to_numpy())['ba'])
               .rename('ba').reset_index())
    out = (fb.groupby(['model', 'classifier', 'layer']).ba
             .agg(ba_fold_mean='mean', ba_fold_sd=lambda x: x.std(ddof=1)).reset_index())
    out['ba_fold_cov_pct'] = 100 * out.ba_fold_sd / out.ba_fold_mean
    return inn.merge(out, on=['model', 'classifier', 'layer'], how='left')


def paper_table(summary):
    """One row per system (rule cvf1_cov): 'mean ± SD [CI low–high]' for each metric, plus the
    pooled BA/AUC with speaker-bootstrap CI."""
    s = summary[summary.rule == 'cvf1_cov'].sort_values('ba_fold_mean', ascending=False)
    rows = []
    for _, r in s.iterrows():
        rec = {'system': r.model, 'classifier': r.classifier}
        for k in METRICS:
            rec[k] = (f"{r[f'{k}_fold_mean']:.3f} ± {r[f'{k}_fold_sd']:.3f} "
                      f"[{r[f'{k}_fold_ci_low']:.3f}–{r[f'{k}_fold_ci_high']:.3f}]")
        rec['ba_cov_pct'] = f'{r.ba_fold_cov_pct:.1f}'
        rec['auc_cov_pct'] = f'{r.auc_fold_cov_pct:.1f}'
        rec['ba_pooled_boot'] = f'{r.ba_pooled:.3f} [{r.ba_ci_low:.3f}–{r.ba_ci_high:.3f}]'
        rec['auc_pooled_boot'] = f'{r.auc_pooled:.3f} [{r.auc_ci_low:.3f}–{r.auc_ci_high:.3f}]'
        rows.append(rec)
    return pd.DataFrame(rows)


def corrected_ttest(d, ratio=1 / (N_OUTER - 1)):
    """Nadeau & Bengio (2003) corrected resampled t-test; ratio = n_test / n_train."""
    d = np.asarray(d, dtype=float)
    n, m, v = len(d), d.mean(), d.var(ddof=1)
    if v == 0:
        return m, np.nan, (1.0 if m == 0 else np.nan)
    t = m / np.sqrt((1 / n + ratio) * v)
    return m, t, 2 * student_t.sf(abs(t), n - 1)


def _midrank(x):
    j = np.argsort(x, kind='mergesort'); z = x[j]; n = len(x)
    t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def delong(y, p1, p2):
    """Paired DeLong test (fast version, Sun & Xu 2014). Returns AUC1 - AUC2, z, p."""
    y = np.asarray(y); pos = y == 1
    m, n = pos.sum(), (~pos).sum()
    P = np.vstack([p1, p2]).astype(float)
    X, Y = P[:, pos], P[:, ~pos]
    tx = np.array([_midrank(r) for r in X]); ty = np.array([_midrank(r) for r in Y])
    tz = np.array([_midrank(np.concatenate([X[k], Y[k]])) for k in range(2)])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    diff = aucs[0] - aucs[1]
    if var <= 0:
        return diff, np.nan, (1.0 if diff == 0 else np.nan)
    z = diff / np.sqrt(var)
    return diff, z, 2 * norm.sf(abs(z))


def mcnemar(y, p1, p2):
    c1 = (p1 >= 0.5).astype(int) == y; c2 = (p2 >= 0.5).astype(int) == y
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    return b - c, (b, c), (binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0)


def holm(p):
    p = np.asarray(p, dtype=float); out = np.full(len(p), np.nan)
    ok = ~np.isnan(p); q = p[ok]; order = np.argsort(q); m = len(q)
    adj = np.maximum.accumulate((m - np.arange(m)) * q[order]).clip(max=1)
    tmp = np.empty(m); tmp[order] = adj; out[ok] = tmp
    return out


def compare(fold, oof, a, b, family, with_mcnemar=False):
    """a, b : (model, classifier, rule) tuples."""
    fi = fold.set_index(KEYS).sort_index()
    fa = fi.loc[a].set_index(['repeat', 'fold']).ba
    fb = fi.loc[b].set_index(['repeat', 'fold']).ba
    dba, tba, pba = corrected_ttest((fa - fb.reindex(fa.index)).to_numpy())
    oi = oof.set_index(KEYS).sort_index()
    pa = oi.loc[a]; pb = oi.loc[b]
    pa = pa[pa.repeat == 0].set_index('pid'); pb = pb[pb.repeat == 0].set_index('pid').reindex(pa.index)
    dauc, zauc, pauc = delong(pa.y.to_numpy(), pa.proba.to_numpy(), pb.proba.to_numpy())
    rec = {'family': family, 'A': ' | '.join(map(str, a)), 'B': ' | '.join(map(str, b)),
           'delta_ba_fold_mean': dba, 't_ba': tba, 'p_ba': pba,
           'delta_auc_pooled': dauc, 'z_auc': zauc, 'p_auc': pauc}
    if with_mcnemar:
        d, bc, pm = mcnemar(pa.y.to_numpy(), pa.proba.to_numpy(), pb.proba.to_numpy())
        rec.update({'mcnemar_b_c': bc, 'p_mcnemar': pm})
    return rec


def run_tests(fold, oof):
    have = set(map(tuple, oof[KEYS].drop_duplicates().to_numpy()))
    clfs = sorted(oof[oof.classifier != 'selected'].classifier.unique())
    sfms = sorted(m for m in oof.model.unique() if is_sfm(m))
    tests = []
    prim = ('SFM_selected', 'selected', 'cvf1_cov')
    for base in ('baseline_taskspecific_selected', 'baseline_handcrafted_selected',
                 'baseline_duration_selected'):
        b = (base, 'selected', 'cvf1_cov')
        if prim in have and b in have:
            tests.append(compare(fold, oof, prim, b, 'primary: SFM_selected vs reference', True))
    a = ('baseline_taskspecific_selected', 'selected', 'cvf1_cov')
    b = ('baseline_handcrafted_selected', 'selected', 'cvf1_cov')
    if a in have and b in have:
        tests.append(compare(fold, oof, a, b, 'baseline: task-specific vs generic set', True))
    for m in sfms:
        for c in clfs:
            a = (m, c, 'cvf1_cov')
            # family (ii) of the paper: each SFM vs the task-specific acoustic features, same classifier
            for b, fam in [(('baseline_taskspecific', c, 'cvf1_cov'), 'model vs task-specific (same clf)'),
                           ((m, c, 'last'), 'selected layer vs last layer'),
                           ((m, c, 'cvf1'), 'rule cvf1_cov vs cvf1 (cvF1 only)')]:
                if a in have and b in have:
                    tests.append(compare(fold, oof, a, b, fam))
    for small, large in FAMILY_PAIRS:
        for c in clfs:
            a, b = (large, c, 'cvf1_cov'), (small, c, 'cvf1_cov')
            if a in have and b in have:
                tests.append(compare(fold, oof, a, b, 'larger vs smaller (same family, clf)'))
    t = pd.DataFrame(tests)
    if len(t):
        for col in ('p_ba', 'p_auc', 'p_mcnemar'):
            if col in t:
                t[col + '_holm'] = t.groupby('family')[col].transform(lambda s: holm(s.to_numpy()))
    return t


# --------------------------------------------------------------------------- main
def main(task, delta):
    inner, outer = load(task)
    sel = select_all(inner, delta)
    oof = oof_predictions(sel, outer)
    assert oof.proba.notna().all(), 'missing outer predictions for some selected layers'
    out = CV_DIR / task
    summary, fold = summarise(oof)
    freq = (sel[sel.classifier != 'selected'].groupby(KEYS).layer.value_counts(normalize=True)
               .rename('frequency').reset_index())
    sysfreq = (sel[sel.classifier == 'selected'].groupby(['model', 'src_model', 'src_classifier', 'layer'])
                  .size().rename('n_folds').reset_index())
    tests = run_tests(fold, oof)
    summary.to_csv(out / f'summary_{task}.csv', index=False)
    table = paper_table(summary)
    table.to_csv(out / f'table_{task}.csv', index=False, encoding='utf-8-sig')
    xclf = cross_classifier(summary)
    xclf.to_csv(out / f'cov_classifiers_{task}.csv', index=False)
    prof = layer_profile(inner, outer)
    sel_freq = (sel[(sel.classifier != 'selected') & (sel.rule == 'cvf1_cov')]
                   .groupby(['model', 'classifier']).layer.value_counts(normalize=True)
                   .rename('selection_freq').reset_index())
    prof = prof.merge(sel_freq, on=['model', 'classifier', 'layer'], how='left').fillna({'selection_freq': 0})
    prof.to_csv(out / f'layer_profile_{task}.csv', index=False)
    freq.to_csv(out / f'layer_freq_{task}.csv', index=False)
    sysfreq.to_csv(out / f'system_choices_{task}.csv', index=False)
    tests.to_csv(out / f'tests_{task}.csv', index=False)
    oof.to_csv(out / f'oof_selected_{task}.csv', index=False)

    pd.set_option('display.width', 200)
    print(f'\n=== {task}: rule cvf1_cov (delta={delta}); mean ± SD across folds [95% corrected CI] ===')
    print(table[['system', 'classifier', 'ba', 'ba_cov_pct', 'auc', 'auc_cov_pct']].to_string(index=False))
    print('\nBA across the 4 classifiers (fold-mean BA, rule cvf1_cov):')
    print(xclf.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('\nSystem-level choices (model, classifier, layer) over outer folds:')
    print(sysfreq.to_string(index=False))
    if len(tests):
        print('\nTests:')
        print(tests[['family', 'A', 'B', 'delta_ba_fold_mean', 'p_ba_holm', 'delta_auc_pooled',
                     'p_auc_holm']].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print(f'\nSaved -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='vowel_a')
    ap.add_argument('--delta', default='se', help="'se' (1 SE of the best layer) or a number")
    a = ap.parse_args()
    main(a.task, a.delta)
