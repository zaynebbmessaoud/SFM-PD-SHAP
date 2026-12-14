"""
step5_shap_mapping.py -- SHAP-acoustic subsystem attribution from the out-of-fold SHAP values of
step4 (Sections 3.2 and 5.4 of the article).

    python step5_shap_mapping.py --task vowel_a [--n-perm-tau 200 --n-perm-enrich 2000]

For every configuration and outer fold f:
  * importance I_d = mean |phi_d| over the 10 test speakers of f (normalised to sum to 1, so that
    every fold weighs the same and output units cancel);
  * dimension -> acoustic feature mapping on the 90 TRAINING speakers of f only, at SPEAKER level
    (embeddings and task-specific acoustic features averaged over repetitions):
      unthresholded : argmax_k |Pearson r(dim, feature_k)|, no threshold, no duration control
                   (comparison only, Appendix Table A4);
      controlled : (primary) partial correlations given log(duration): dimensions and features
                   are residualised on log-duration (OLS fitted on the training speakers);
                   tau = 95th percentile of max_k |r| under 200 permutations of the speakers'
                   acoustic vectors (per fold). A dimension is assigned to
                     'Duration'   if |r(dim, log dur)| >= tau and exceeds its best partial |r|;
                     a subsystem  if its best partial |r| >= tau (subsystem of that feature);
                     'Unassigned' otherwise;
    For the handcrafted baseline the features ARE acoustic: direct assignment (subsystems.json).
  * subsystem share = sum of I_d over the dimensions assigned to the subsystem.

Across folds: mean, SD, min, max of the shares. Enrichment (controlled and direct mappings):
the observed mean share of subsystem s is compared with a null in which the feature -> subsystem
labels are permuted (subsystem sizes kept), jointly for all folds; ratio = observed / null mean,
p = (1 + #null >= observed) / (1 + B), Holm across subsystems within a configuration. This
answers the subsystem-size bias (12 / 5 / 38 features for the vowel).

Outputs (results_cv/<task>/shap/):
  subsystems_<task>.csv  config, mapping, subsystem, share mean/SD/min/max, per-feature share,
                         null share, enrichment, p, p_holm
  mapping_<task>.csv     per config x fold: model, classifier, layer, explainer, tau, % dims and
                         % SHAP mass per category, median |r| of assigned dims, checks
  features_<task>.csv    per config: SHAP mass per acoustic feature (controlled), mean / SD over folds
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd

from common import BASE_DIR, TASKS
from common_cv import CV_DIR

POOLED_DIR = BASE_DIR / 'pooled'
EXTRA = ['Duration', 'Unassigned']


def zscore(a):
    a = a - a.mean(0)
    s = a.std(0)
    return np.divide(a, s, out=np.zeros_like(a), where=s > 1e-12)


def corr(a, b):
    """Pearson r between the columns of a (n, p) and b (n, q) -> (p, q)."""
    return zscore(a).T @ zscore(b) / len(a)


def residualise(a, d):
    Z = np.column_stack([np.ones_like(d), d])
    beta, *_ = np.linalg.lstsq(Z, a, rcond=None)
    return a - Z @ beta


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(run, 1.0)
    return adj


class Acoustic:
    def __init__(self, task):
        p = BASE_DIR / 'cache_baseline_task' / task
        X = np.load(p / 'X.npy').astype(float)                    # (N, R, F)
        self.pids = [str(s) for s in np.load(p / 'pids.npy', allow_pickle=True).tolist()]
        self.names = [str(n) for n in np.load(p / 'feature_names.npy', allow_pickle=True)]
        with warnings.catch_warnings():                            # all-NaN cells -> imputed later
            warnings.simplefilter('ignore', RuntimeWarning)
            self.A = np.nanmean(X, axis=1)                         # speaker level
        subs = json.load(open(p / 'subsystems.json'))
        self.subsystems = list(subs)
        f2s = {f: s for s, fs in subs.items() for f in fs}
        self.sub_of = np.array([self.subsystems.index(f2s[n]) if n in f2s else -1 for n in self.names])
        dur = pd.read_csv(CV_DIR / f'durations_{task}.csv', dtype={'pid': str})
        dur['logd'] = np.log(dur.dur_s)
        ld = dur.groupby('pid', sort=False).logd.mean()
        assert list(ld.index) == self.pids
        self.logdur = ld.to_numpy()

    def train_matrix(self, tr):
        A = self.A[tr].copy()
        med = np.nanmedian(A, axis=0)
        idx = np.where(np.isnan(A))
        A[idx] = np.take(med, idx[1])
        return A


def speaker_embeddings(task, src_model, layer, pids):
    z = np.load(POOLED_DIR / task / f'{src_model}.npz', allow_pickle=True)
    assert [str(s) for s in z['pids']] == pids
    R = int(z['n_reps'])
    X = z[f'L{layer}'].astype(float)
    return X.reshape(len(pids), R, -1).mean(1)


def map_fold(E, A, d, sub_of, S, n_perm, rng):
    """Return dict mapping -> (D, S+2) assignment weights, plus diagnostics."""
    D = E.shape[1]
    out, diag = {}, {}
    # unthresholded: raw r, argmax, no threshold, no duration category
    r_raw = corr(E, A)
    best = np.abs(r_raw).argmax(1)
    W = np.zeros((D, S + 2))
    s_best = sub_of[best]
    W[np.arange(D), np.where(s_best >= 0, s_best, S + 1)] = 1
    out['unthresholded'] = W
    # controlled: partial r given log-duration, permutation tau
    Er, Ar = residualise(E, d), residualise(A, d)
    r_p = corr(Er, Ar)
    r_dur = corr(E, d[:, None])[:, 0]
    zE, zA = zscore(Er), zscore(Ar)
    null = np.empty((n_perm, D))
    for b in range(n_perm):
        null[b] = np.abs(zE.T @ zA[rng.permutation(len(zA))] / len(zA)).max(1)
    tau = float(np.quantile(null, 0.95))
    bk = np.abs(r_p).argmax(1)
    br = np.abs(r_p[np.arange(D), bk])
    is_dur = (np.abs(r_dur) >= tau) & (np.abs(r_dur) > br)
    is_sub = ~is_dur & (br >= tau) & (sub_of[bk] >= 0)
    W = np.zeros((D, S + 2))
    W[np.where(is_sub)[0], sub_of[bk[is_sub]]] = 1
    W[is_dur, S] = 1
    W[~is_sub & ~is_dur, S + 1] = 1
    out['controlled'] = W
    diag.update(tau=tau, best_feature=bk, assigned=is_sub, is_dur=is_dur,
                median_abs_r_assigned=float(np.median(br[is_sub])) if is_sub.any() else np.nan,
                pct_dims_subsystem=100 * is_sub.mean(), pct_dims_duration=100 * is_dur.mean())
    return out, diag


def main(task, n_perm_tau, n_perm_enrich):
    rng = np.random.default_rng(0)
    ac = Acoustic(task)
    S, cats = len(ac.subsystems), ac.subsystems + EXTRA
    folds = np.load(CV_DIR / f'folds_{task}.npz', allow_pickle=True)
    pids = [str(p) for p in folds['pids']]
    assert pids == ac.pids
    fold_id = folds['fold_id'][0]
    shap_dir = CV_DIR / task / 'shap'
    sub_rows, map_rows, feat_rows = [], [], []
    n_feat = np.array([(ac.sub_of == s).sum() for s in range(S)])
    for js in sorted(shap_dir.glob('phi_*.json')):
        meta = json.load(open(js))
        cfg = meta['config']
        phi = np.load(js.with_suffix('.npz'), allow_pickle=True)
        shares = {m: [] for m in ('unthresholded', 'controlled', 'direct')}
        enrich_inputs = []        # per fold: (I, best_feature, assigned mask)
        fmass = []
        for fm in meta['folds']:
            f = fm['fold']
            I = np.abs(phi[f'phi_f{f}']).mean(0)
            I = I / I.sum()
            tr = np.where(fold_id != f)[0]
            A = ac.train_matrix(tr)
            row = {'config': cfg, 'fold': f, 'src_model': fm['src_model'],
                   'classifier': fm['classifier'], 'layer': fm['layer'],
                   'explainer': fm['explainer'], 'output_space': fm['output_space'],
                   'additivity_max_abs_err': fm['additivity_max_abs_err'],
                   'repro_max_abs_diff': fm['repro_max_abs_diff']}
            if fm['src_model'].startswith('baseline_'):
                assert fm['feature_names'] == ac.names
                W = np.zeros((len(I), S + 2))
                W[np.arange(len(I)), np.where(ac.sub_of >= 0, ac.sub_of, S + 1)] = 1
                shares['direct'].append(I @ W)
                enrich_inputs.append((I, np.arange(len(I)), np.ones(len(I), bool)))
                fmass.append(I)
            else:
                E = speaker_embeddings(task, fm['src_model'], fm['layer'], pids)[tr]
                Ws, dg = map_fold(E, A, ac.logdur[tr], ac.sub_of, S, n_perm_tau, rng)
                for m, W in Ws.items():
                    shares[m].append(I @ W)
                enrich_inputs.append((I, dg['best_feature'], dg['assigned']))
                fm_k = np.zeros(len(ac.names))
                np.add.at(fm_k, dg['best_feature'][dg['assigned']], I[dg['assigned']])
                fmass.append(fm_k)
                Wc = Ws['controlled']
                row.update(tau=dg['tau'], pct_dims_subsystem=dg['pct_dims_subsystem'],
                           pct_dims_duration=dg['pct_dims_duration'],
                           pct_dims_unassigned=100 - dg['pct_dims_subsystem'] - dg['pct_dims_duration'],
                           pct_mass_duration=100 * (I @ Wc)[S],
                           pct_mass_unassigned=100 * (I @ Wc)[S + 1],
                           median_abs_r_assigned=dg['median_abs_r_assigned'])
            map_rows.append(row)
        # enrichment: permute feature -> subsystem labels, jointly over folds
        def fold_shares(sub_of):
            return np.mean([[I[a & (sub_of[b] == s)].sum() for s in range(S)]
                            for I, b, a in enrich_inputs], axis=0)
        obs = fold_shares(ac.sub_of)
        null = np.array([fold_shares(rng.permutation(ac.sub_of)) for _ in range(n_perm_enrich)])
        p = (1 + (null >= obs[None, :]).sum(0)) / (1 + n_perm_enrich)
        p_h = holm(p)
        primary = 'direct' if shares['direct'] else 'controlled'
        for m, lst in shares.items():
            if not lst:
                continue
            a = 100 * np.array(lst)
            per_feat = a[:, :S].mean(0) / n_feat
            per_feat = 100 * per_feat / per_feat.sum()
            for k, c in enumerate(cats):
                r = {'config': cfg, 'mapping': m, 'subsystem': c,
                     'n_features': int(n_feat[k]) if k < S else np.nan,
                     'share_mean': a[:, k].mean(), 'share_sd': a[:, k].std(ddof=1),
                     'share_min': a[:, k].min(), 'share_max': a[:, k].max(),
                     'share_per_feature_norm': per_feat[k] if k < S else np.nan}
                if m == primary and k < S:
                    r.update(null_share=100 * null[:, k].mean(),
                             enrichment=obs[k] / null[:, k].mean() if null[:, k].mean() > 0 else np.nan,
                             p_enrich=p[k], p_enrich_holm=p_h[k])
                sub_rows.append(r)
        fm_arr = 100 * np.array(fmass)
        for k, n in enumerate(ac.names):
            feat_rows.append({'config': cfg, 'feature': n,
                              'subsystem': ac.subsystems[ac.sub_of[k]] if ac.sub_of[k] >= 0 else 'Unassigned',
                              'mass_mean': fm_arr[:, k].mean(), 'mass_sd': fm_arr[:, k].std(ddof=1)})
        print(f'{cfg}: ' + ', '.join(f'{c} {100 * np.mean(shares[primary], 0)[k]:.1f}%'
                                     for k, c in enumerate(cats)), flush=True)
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(shap_dir / f'subsystems_{task}.csv', index=False)
    pd.DataFrame(map_rows).to_csv(shap_dir / f'mapping_{task}.csv', index=False)
    feat = pd.DataFrame(feat_rows).sort_values(['config', 'mass_mean'], ascending=[True, False])
    feat['rank'] = feat.groupby('config').cumcount() + 1
    feat.to_csv(shap_dir / f'features_{task}.csv', index=False)
    print(f'saved {shap_dir}/subsystems_{task}.csv, mapping_{task}.csv, features_{task}.csv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=list(TASKS))
    ap.add_argument('--n-perm-tau', type=int, default=200)
    ap.add_argument('--n-perm-enrich', type=int, default=2000)
    a = ap.parse_args()
    main(a.task, a.n_perm_tau, a.n_perm_enrich)
