"""
Appendix Table A3 -- stability-aware rule (cvf1_cov) vs cvF1-only selection: BA difference,
Holm-corrected tests, fold-level SD, agreement on the selected layer and modal-layer frequency.

    python figures/tableA3_rule_comparison.py [--results $PD_BASE_DIR/results_cv]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_cv import CV_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=str(CV_DIR), help='results_cv folder written by the pipeline')
_a = ap.parse_args()
R = _a.results

import pandas as pd, numpy as np
from common_cv import select_row  # noqa: E402  same rule as the pipeline
for t in ['vowel_a', 'ddk', 'sentence']:
    s = pd.read_csv(f'{R}/{t}/summary_{t}.csv')
    s = s[~s.model.str.contains('baseline|selected|padded') & (s.classifier != 'selected')]
    a = s[s.rule == 'cvf1_cov'].set_index(['model', 'classifier'])
    b = s[s.rule == 'cvf1'].set_index(['model', 'classifier'])
    d = 100 * (a.ba_fold_mean - b.ba_fold_mean)
    dsd = 100 * (a.ba_fold_sd - b.ba_fold_sd)
    tests = pd.read_csv(f'{R}/{t}/tests_{t}.csv')
    tt = tests[tests.family.str.startswith('rule cvf1_cov vs cvf1')]
    # selections per fold from inner files
    same, mod_a, mod_b, cov_a, cov_b = [], [], [], [], []
    for m in a.index.get_level_values(0).unique():
        inn = pd.read_csv(f'{R}/{t}/inner_{m}.csv'); inn = inn[inn.repeat == 0]
        for c, g in inn.groupby('classifier'):
            la, lb, ca, cb = [], [], [], []
            for f, gf in g.groupby('fold'):
                gf = gf.reset_index(drop=True)
                ia, ib = select_row(gf, 'cvf1_cov', 'se'), select_row(gf, 'cvf1', 'se')
                la.append(gf.loc[ia, 'layer']); lb.append(gf.loc[ib, 'layer'])
                ca.append(gf.loc[ia, 'cv_cov_pct']); cb.append(gf.loc[ib, 'cv_cov_pct'])
            la, lb = np.array(la), np.array(lb)
            same.append((la == lb).mean())
            cov_a += ca; cov_b += cb
            mod_a.append(pd.Series(la).value_counts().iloc[0] / len(la))
            mod_b.append(pd.Series(lb).value_counts().iloc[0] / len(lb))
    print(f'{t}: inner-fold CoV of the selected layer {np.mean(cov_a):.1f} (stability-aware) / {np.mean(cov_b):.1f} (cvF1 only)')
    print(f'{t}: n={len(d)} dBA mean {d.mean():+.2f} [{d.min():+.1f},{d.max():+.1f}], pos {int((d>0).sum())} zero {int((d==0).sum())} neg {int((d<0).sum())}; '
          f'p_holm<0.05: {(tt.p_ba_holm<0.05).sum()}/{len(tt)}; dSD mean {dsd.mean():+.2f} (lower SD in {int((dsd<0).sum())}, higher {int((dsd>0).sum())}); '
          f'same layer {100*np.mean(same):.0f}% of folds; modal-layer freq cov {100*np.mean(mod_a):.0f}% vs cvf1 {100*np.mean(mod_b):.0f}%')
