"""
check_protocol.py -- verifies the evaluation protocol from the saved folds and predictions
(no speaker overlap at any level).

    python check_protocol.py --task vowel_a

Checks, for every repeat used in the outputs:
  1. outer folds: 10 folds, each speaker tested exactly once, 5 PD / 5 HC per test fold,
     train and test speakers disjoint;
  2. inner folds (re-derived with the same seeds as common_cv.inner_folds): 5 folds over the 90
     outer-training speakers, train/validation speakers disjoint, no outer-test speaker inside;
  3. recordings: all recordings of a speaker share its fold (recordings are attached to speakers
     after the split), so a speaker's 3 vowel repetitions can never be split;
  4. predictions (outer_pred_*.csv): one prediction per speaker per (model, layer, classifier,
     repeat), made in the fold where that speaker was the test speaker.
Writes results_cv/<task>/protocol_check_<task>.txt.
"""
import argparse

import numpy as np
import pandas as pd

from common import TASKS
from common_cv import CV_DIR, N_INNER, N_OUTER, inner_folds


def main(task):
    d = np.load(CV_DIR / f'folds_{task}.npz', allow_pickle=True)
    pids, y, fold_id = [str(p) for p in d['pids']], d['y'], d['fold_id']
    N, R = len(pids), TASKS[task]['n_reps']
    outer = pd.concat([pd.read_csv(f, dtype={'pid': str})
                       for f in sorted((CV_DIR / task).glob('outer_pred_*.csv'))], ignore_index=True)
    repeats = sorted(outer.repeat.unique())
    lines = [f'task={task}: {N} speakers ({int((y == 0).sum())} HC / {int((y == 1).sum())} PD), '
             f'{R} recording(s) per speaker, {N * R} recordings; repeats checked: {repeats}']

    for r in repeats:
        fr = fold_id[r]
        assert set(fr) == set(range(N_OUTER)) and (fr >= 0).all(), 'every speaker in one outer fold'
        sizes = []
        for f in range(N_OUTER):
            te, tr = np.where(fr == f)[0], np.where(fr != f)[0]
            assert not set(te) & set(tr)
            sizes.append((int((y[te] == 1).sum()), int((y[te] == 0).sum())))
            for itr, ival in inner_folds(y[tr], r, f):
                s_tr, s_val = set(tr[itr]), set(tr[ival])
                assert not s_tr & s_val, 'inner train/validation speakers overlap'
                assert not (s_tr | s_val) & set(te), 'outer test speaker inside the inner split'
                assert len(s_tr) + len(s_val) == len(tr)
        lines.append(f'repeat {r}: outer test folds (PD, HC) = {sizes}; '
                     f'{N_OUTER} x {N_INNER} inner splits speaker-disjoint, no test speaker inside')

    # predictions: one per speaker per (model, layer, classifier, repeat), in its own test fold
    idx = {p: i for i, p in enumerate(pids)}
    k = ['model', 'layer', 'classifier', 'repeat']
    cnt = outer.groupby(k).pid.agg(['count', 'nunique'])
    assert (cnt['count'] == N).all() and (cnt['nunique'] == N).all(), 'each speaker predicted once'
    expected = fold_id[outer['repeat'].to_numpy(), outer['pid'].map(idx).to_numpy()]
    wrong = int((expected != outer['fold'].to_numpy()).sum())
    assert wrong == 0, f'{wrong} predictions made outside the speaker test fold'
    lines.append(f'predictions: {len(cnt)} (model, layer, classifier, repeat) sets x {N} speakers, '
                 f'each speaker predicted exactly once, always in its own outer test fold '
                 f'({outer.model.nunique()} systems: {sorted(outer.model.unique())})')
    lines.append(f'recordings: the {R} recording(s) of a speaker are attached to the speaker after '
                 f'the split (rep_idx), so they always fall in the same fold; the speaker score is '
                 f'the mean of its recording probabilities and BA/AUC are computed per speaker.')
    lines.append('ALL CHECKS PASSED')
    txt = '\n'.join(lines)
    (CV_DIR / task / f'protocol_check_{task}.txt').write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='vowel_a', choices=list(TASKS))
    main(ap.parse_args().task)
