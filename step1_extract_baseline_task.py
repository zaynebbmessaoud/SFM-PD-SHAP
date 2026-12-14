"""
step1_extract_baseline_task.py -- TASK-SPECIFIC handcrafted feature sets (primary acoustic baseline).

    python step1_extract_baseline_task.py --task vowel_a     # after step1_extract_baseline.py

Starts from the generic feature cache (cache_baseline/<task>, 57/60/57 features), keeps only
the features that are meaningful for the task, and adds:
  HNR_mean, HNR_std  harmonics-to-noise ratio in dB (Praat cross-correlation harmonicity,
                     undefined frames removed) -- REPLACES NHR_mean / NHR_std in every task
  PPE                pitch period entropy (vowel only; Little et al., 2009): F0 contour of the
                     voiced frames in semitones, mean removed, whitened by a 2nd-order linear
                     predictor (least squares), Shannon entropy (bits) of the residual histogram
                     with fixed 0.1-semitone bins over [-10, 10] semitones
  pause_rate, speech_rate  (sentence only) same functions as the DDK pause rate and DDK rate
Jitter, shimmer, APQ and PPQ are kept for the vowel and the sentence, and dropped for DDK.
The generic-set "MPT" (longest continuous voiced run) is dropped for vowel and sentence and kept
for DDK under its real name, longest_voiced_segment. "VOT" is a proxy: the mean latency from a
detected onset to the next voiced segment (stop bursts are not segmented).

Writes <BASE_DIR>/cache_baseline_task/<task>/{X.npy, y.npy, pids.npy, feature_names.npy,
subsystems.json}; same speaker order as the generic cache (checked).
"""
import argparse
import json

import numpy as np
import parselmouth
from tqdm import tqdm

from step1_extract_baseline import (CACHE_DIR as GENERIC_DIR, SR, _pauses, _syllable_onsets,
                                    load_dataset)
from common import BASE_DIR

OUT_DIR = BASE_DIR / 'cache_baseline_task'

MFCC = [f'MFCC_{i}' for i in range(1, 13)] + [f'MFCC_{i}_d1' for i in range(1, 13)] + \
       [f'MFCC_{i}_d2' for i in range(1, 13)]
F0_INT = ['F0_mean', 'F0_std_hz', 'F0_var_semitones', 'intensity_mean', 'intensity_std']
HNR = ['HNR_mean', 'HNR_std']
GLOTTAL = ['CPP', 'GNE_mean', 'GNE_std', 'log_energy_mean']

# subsystem -> ordered feature list, per task
TASK_SETS = {
    'vowel_a': {
        'Respiration & Phonation': ['jitter', 'PPQ', 'shimmer', 'APQ'] + HNR + GLOTTAL +
                                   ['unvoiced_rate', 'PPE'],
        'Prosody & Speech Timing': F0_INT,
        'Articulation': MFCC + ['F1', 'F2'],
    },
    'ddk': {
        'Respiration & Phonation': HNR + GLOTTAL,
        'Prosody & Speech Timing': F0_INT,
        'Articulation': MFCC + ['F1', 'F2', 'VOT', 'unvoiced_rate', 'longest_voiced_segment',
                                'syllable_duration_mean', 'pause_rate', 'DDK_rate',
                                'DDK_regularity'],
    },
    'sentence': {
        'Respiration & Phonation': ['jitter', 'PPQ', 'shimmer', 'APQ'] + HNR + GLOTTAL,
        'Prosody & Speech Timing': F0_INT + ['unvoiced_rate', 'syllable_duration_mean',
                                             'pause_rate', 'speech_rate'],
        'Articulation': MFCC + ['F1', 'F2'],
    },
}
RENAMED = {'longest_voiced_segment': 'MPT'}        # new name -> name in the generic cache


def hnr_db(snd):
    h = snd.to_harmonicity_cc(minimum_pitch=60).values[0]
    h = h[np.isfinite(h) & (h > -200)]
    return (float(h.mean()), float(h.std())) if len(h) else (np.nan, np.nan)


def ppe(snd, bin_width=0.1, lim=10.0):
    f0 = snd.to_pitch(pitch_floor=60, pitch_ceiling=500).selected_array['frequency']
    f0 = f0[f0 > 0]
    if len(f0) < 10:
        return np.nan
    s = 12 * np.log2(f0)
    s = s - s.mean()
    A = np.column_stack([s[1:-1], s[:-2]])           # AR(2) whitening, least squares
    coef, *_ = np.linalg.lstsq(A, s[2:], rcond=None)
    e = np.clip(s[2:] - A @ coef, -lim, lim)
    p, _ = np.histogram(e, bins=np.arange(-lim, lim + bin_width, bin_width))
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def extra_features(audio, task):
    snd = parselmouth.Sound(audio, SR)
    f = dict(zip(HNR, hnr_db(snd)))
    if task == 'vowel_a':
        f['PPE'] = ppe(snd)
    if task == 'sentence':
        n_pauses, dur = _pauses(audio, SR)
        f['pause_rate'] = n_pauses / dur if dur > 0 else np.nan
        f['speech_rate'] = len(_syllable_onsets(audio, SR)) / dur if dur > 0 else np.nan
    return f


def main(task):
    src = GENERIC_DIR / task
    X0 = np.load(src / 'X.npy')
    names0 = np.load(src / 'feature_names.npy', allow_pickle=True).tolist()
    pids = [str(p) for p in np.load(src / 'pids.npy', allow_pickle=True).tolist()]
    y = np.load(src / 'y.npy')

    patient_audio, _ = load_dataset(task)
    assert sorted(patient_audio) == pids, 'audio speakers differ from the generic cache'
    N, R, _ = X0.shape
    extra = [[extra_features(a, task) for a in patient_audio[p]] for p in tqdm(pids, desc=task)]

    sets = TASK_SETS[task]
    names = [f for feats in sets.values() for f in feats]
    X = np.full((N, R, len(names)), np.nan, dtype=np.float32)
    for j, f in enumerate(names):
        src_name = RENAMED.get(f, f)
        if src_name in names0:
            X[:, :, j] = X0[:, :, names0.index(src_name)]
        else:
            X[:, :, j] = [[extra[i][r][f] for r in range(R)] for i in range(N)]

    out = OUT_DIR / task
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'X.npy', X); np.save(out / 'y.npy', y)
    np.save(out / 'pids.npy', np.array(pids, dtype=object))
    np.save(out / 'feature_names.npy', np.array(names, dtype=object))
    json.dump(sets, open(out / 'subsystems.json', 'w'), indent=2)
    dropped = sorted(set(names0) - {RENAMED.get(f, f) for f in names})
    print(f'{task}: {len(names)} features (' +
          ', '.join(f'{k} {len(v)}' for k, v in sets.items()) + ')')
    print(f'  dropped from the generic set: {dropped}')
    print(f'  NaN: {int(np.isnan(X).sum())} ({100 * np.isnan(X).mean():.2f}%)  -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='vowel_a', choices=list(TASK_SETS))
    main(ap.parse_args().task)
