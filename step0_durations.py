"""
step0_durations.py -- recording durations per task (used for pooling and for the
duration-only reference).

    python step0_durations.py --task vowel_a

Writes results_cv/durations_<task>.csv : pid, rep, label, n_samples, dur_s, truncated
Prints a PD vs HC comparison (Mann-Whitney U, rank-biserial effect size, AUC of duration alone).
Recording order is the one used by step1_extract.py (same loader, same sorted speaker list).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import SR, T_MAX_CAP, TASKS
from common_cv import CV_DIR, WHISPER_HOP
from step1_extract import load_dataset


def main(task):
    n_reps = TASKS[task]['n_reps']
    patient_audio, labels = load_dataset(task)
    pids = sorted(p for p, a in patient_audio.items() if len(a) == n_reps)
    rows = []
    for pid in pids:
        for r, a in enumerate(patient_audio[pid]):
            n = len(a)
            rows.append({'pid': pid, 'rep': r, 'label': labels[pid], 'n_samples': n,
                         'dur_s': n / SR, 'truncated': int(np.ceil(n / WHISPER_HOP) > T_MAX_CAP)})
    df = pd.DataFrame(rows)
    CV_DIR.mkdir(parents=True, exist_ok=True)
    out = CV_DIR / f'durations_{task}.csv'
    df.to_csv(out, index=False)

    spk = df.groupby(['pid', 'label'], as_index=False).dur_s.mean()
    hc, pd_ = spk[spk.label == 0].dur_s, spk[spk.label == 1].dur_s
    u, p = mannwhitneyu(pd_, hc, alternative='two-sided')
    auc = u / (len(pd_) * len(hc))                 # P(dur_PD > dur_HC)
    print(f'\n{task}: {len(spk)} speakers, {len(df)} recordings -> {out}')
    print(f'  duration HC  median {hc.median():.2f} s  [IQR {hc.quantile(.25):.2f}-{hc.quantile(.75):.2f}]')
    print(f'  duration PD  median {pd_.median():.2f} s  [IQR {pd_.quantile(.25):.2f}-{pd_.quantile(.75):.2f}]')
    print(f'  Mann-Whitney U={u:.0f}  p={p:.4f}  rank-biserial r={2 * auc - 1:+.3f}  AUC(duration)={auc:.3f}')
    print(f'  recordings > {T_MAX_CAP * WHISPER_HOP / SR:.2f} s (truncated in cache): '
          f'{df.truncated.sum()} / {len(df)}  (HC {df[df.label == 0].truncated.sum()}, '
          f'PD {df[df.label == 1].truncated.sum()})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='vowel_a', choices=list(TASKS))
    main(ap.parse_args().task)
