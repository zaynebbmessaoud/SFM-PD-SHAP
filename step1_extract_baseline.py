# ══════════════════════════════════════════════════════════════════════════════
# step1_extract_baseline.py  —  Handcrafted acoustic feature baseline
#
# Extracts classical (non-SSL) features per SUBSYSTEMS:
#   Respiration & Phonation : MPT, VOT, jitter, shimmer, APQ, PPQ, NHR, CPP, GNE, log-energy
#   Articulation            : MFCC 1-12 (+ delta, delta2), F1, F2
#   Prosody & Speech Timing : F0 stats, intensity stats, unvoiced_rate, syllable_duration_mean
#   DDK-only extras         : pause_rate, DDK_rate, DDK_regularity
#
# The output is the generic feature set (57 / 60 / 57 features), from which
# step1_extract_baseline_task.py builds the task-specific sets.
#
# Usage:
#   python step1_extract_baseline.py --task vowel_a
#   python step1_extract_baseline.py --task ddk
#   python step1_extract_baseline.py --task sentence --force
# ══════════════════════════════════════════════════════════════════════════════

import argparse, os, warnings
import numpy as np
import librosa
import scipy.signal
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

warnings.filterwarnings('ignore')

try:
    import parselmouth
    from parselmouth.praat import call as praat_call
except ImportError:
    raise ImportError(
        'praat-parselmouth is required for the handcrafted baseline.\n'
        'Run:  pip install praat-parselmouth')


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG  (mirrors step1_extract.py)
# ══════════════════════════════════════════════════════════════════════════════

# Paths are taken from common.py (PD_BASE_DIR / PD_AUDIO_DIR environment variables).
from common import BASE_DIR, _A_DATA, _DDK_ROOT, _SEN_ROOT
CACHE_DIR = BASE_DIR / 'cache_baseline'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TASKS = {
    'vowel_a': {
        'dirs':   [(_A_DATA / 'A_control' / 'A', 0),
                   (_A_DATA / 'A_path'    / 'A', 1)],
        'n_reps': 3,
        'suffix': '_a',
    },
    'ddk': {
        'dirs':   [(_DDK_ROOT / 'HC', 0),
                   (_DDK_ROOT / 'PD', 1)],
        'n_reps': 1,
        'suffix': '_pataka',
    },
    'sentence': {
        'dirs':   [(_SEN_ROOT / 'HC', 0),
                   (_SEN_ROOT / 'PD', 1)],
        'n_reps': 1,
        'suffix': '_loslibros',
    },
}

SR = 16000

# ── Subsystem / feature registry ──────────────────────────────
SUBSYSTEMS = {
    'Respiration & Phonation': [
        'MPT', 'VOT',
        'jitter', 'shimmer', 'APQ', 'PPQ',
        'NHR_mean', 'NHR_std',
        'CPP', 'GNE_mean', 'GNE_std',
        'log_energy_mean',
    ],
    'Articulation': (
        [f'MFCC_{i}'     for i in range(1, 13)] +
        [f'MFCC_{i}_d1'  for i in range(1, 13)] +
        [f'MFCC_{i}_d2'  for i in range(1, 13)] +
        ['F1', 'F2']
    ),
    'Prosody & Speech Timing': [
        'F0_mean', 'F0_std_hz', 'F0_var_semitones',
        'intensity_mean', 'intensity_std',
        'unvoiced_rate', 'syllable_duration_mean',
    ],
}

DDK_EXTRA_FEATURES = ['pause_rate', 'DDK_rate', 'DDK_regularity']

def feature_names_for_task(task):
    names = []
    for feats in SUBSYSTEMS.values():
        names.extend(feats)
    if task == 'ddk':
        names.extend(DDK_EXTRA_FEATURES)
    return names

FEATURE_TO_SUBSYSTEM = {}
for _sys, _feats in SUBSYSTEMS.items():
    for _f in _feats:
        FEATURE_TO_SUBSYSTEM[_f] = _sys
for _f in DDK_EXTRA_FEATURES:
    FEATURE_TO_SUBSYSTEM[_f] = 'DDK Timing'


# ══════════════════════════════════════════════════════════════════════════════
# DATASET LOADING  (identical logic to step1_extract.py)
# ══════════════════════════════════════════════════════════════════════════════

def _pid_from_filename(fname, suffix):
    stem = Path(fname).stem
    if suffix == '_a':
        return stem[:-2]
    return stem[: -len(suffix)]

def load_dataset(task):
    cfg    = TASKS[task]
    n_reps = cfg['n_reps']
    suffix = cfg['suffix']
    patient_data = defaultdict(list)
    labels       = {}

    for label_dir, label in cfg['dirs']:
        if not label_dir.exists():
            print(f'WARNING: {label_dir} missing — skipping')
            continue
        for fname in sorted(os.listdir(label_dir)):
            if not fname.endswith('.wav'):
                continue
            pid = _pid_from_filename(fname, suffix)
            audio, _ = librosa.load(str(label_dir / fname), sr=SR)
            patient_data[pid].append(audio)
            if pid in labels and labels[pid] != label:
                print(f'WARNING: PID {pid} has conflicting labels — skipping')
                continue
            labels[pid] = label

    bad = {pid: len(v) for pid, v in patient_data.items() if len(v) != n_reps}
    if bad:
        print(f'WARNING patients without {n_reps} reps: {bad}')

    hc = sum(v == 0 for v in labels.values())
    pd_ = sum(v == 1 for v in labels.values())
    print(f'Task={task}  Loaded {len(patient_data)} patients  HC={hc}  PD={pd_}')
    return dict(patient_data), labels


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTORS
# ══════════════════════════════════════════════════════════════════════════════

def _safe(fn, default=np.nan):
    try:
        v = fn()
        if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
            return default
        return float(v)
    except Exception:
        return default


def _voiced_segments(f0, times, min_dur=0.03):
    """Return list of (start_t, end_t) for continuous voiced runs."""
    voiced_mask = f0 > 0
    segs, start = [], None
    for i, v in enumerate(voiced_mask):
        if v and start is None:
            start = times[i]
        elif not v and start is not None:
            if times[i] - start >= min_dur:
                segs.append((start, times[i]))
            start = None
    if start is not None and times[-1] - start >= min_dur:
        segs.append((start, times[-1]))
    return segs


def _gne(audio, sr, n_bands=5, band_hz=1000, low=500, high=5000):
    """Simplified Glottal-to-Noise Excitation ratio (Michaelis et al., 1997 style
    approximation): Hilbert-envelope correlation between non-adjacent narrow bands.
    Returns (mean, std) over the tested band pairs."""
    try:
        edges = np.linspace(low, high, n_bands + 1)
        envs = []
        for i in range(n_bands):
            lo, hi = edges[i], edges[i + 1]
            sos = scipy.signal.butter(4, [lo, hi], btype='band', fs=sr, output='sos')
            filtered = scipy.signal.sosfiltfilt(sos, audio)
            env = np.abs(scipy.signal.hilbert(filtered))
            envs.append(env)
        corrs = []
        for i in range(n_bands):
            for j in range(i + 2, n_bands):   # non-adjacent bands only
                c = np.corrcoef(envs[i], envs[j])[0, 1]
                if not np.isnan(c):
                    corrs.append(c)
        if not corrs:
            return np.nan, np.nan
        return float(np.mean(corrs)), float(np.std(corrs))
    except Exception:
        return np.nan, np.nan


def _syllable_onsets(audio, sr, min_dist_s=0.12):
    """Peak-pick the energy envelope onset curve to find syllable pulses.
    Works for both vowel repetitions and DDK /pa-ta-ka/ bursts."""
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=256)
    hop_s = 256 / sr
    min_dist_frames = max(1, int(min_dist_s / hop_s))
    peaks, _ = scipy.signal.find_peaks(onset_env, distance=min_dist_frames,
                                        prominence=np.std(onset_env) * 0.5)
    onset_times = peaks * hop_s
    return onset_times


def _pauses(audio, sr, frame_length=1024, hop_length=256, min_pause_s=0.10,
            db_thresh_percentile=25):
    rms = librosa.feature.rms(y=audio, frame_length=frame_length,
                               hop_length=hop_length)[0]
    db  = librosa.amplitude_to_db(rms, ref=np.max)
    thresh = np.percentile(db, db_thresh_percentile)
    silent  = db < thresh
    hop_s   = hop_length / sr
    n_pauses, run = 0, 0
    for s in silent:
        if s:
            run += 1
        else:
            if run * hop_s >= min_pause_s:
                n_pauses += 1
            run = 0
    if run * hop_s >= min_pause_s:
        n_pauses += 1
    duration_s = len(audio) / sr
    return n_pauses, duration_s


def extract_handcrafted_features(audio, sr, task):
    """Returns dict feature_name -> float. Missing/failed features = np.nan
    (imputed later at training time)."""
    feats = {}
    duration_s = len(audio) / sr
    snd = parselmouth.Sound(audio, sr)

    # ── Pitch / F0 ─────────────────────────────────────────────────────────
    pitch = snd.to_pitch(pitch_floor=60, pitch_ceiling=500)
    f0_arr = pitch.selected_array['frequency']
    times  = pitch.xs()
    voiced = f0_arr[f0_arr > 0]

    feats['F0_mean']   = _safe(lambda: np.mean(voiced))
    feats['F0_std_hz'] = _safe(lambda: np.std(voiced))
    feats['F0_var_semitones'] = _safe(
        lambda: 12 * np.std(np.log2(voiced)) if len(voiced) > 1 else np.nan)
    feats['unvoiced_rate'] = _safe(
        lambda: 1.0 - (len(voiced) / len(f0_arr)) if len(f0_arr) else np.nan)

    # ── Jitter / shimmer / PPQ / APQ (Praat) ─────────────────────────────────
    point_process = praat_call(snd, "To PointProcess (periodic, cc)", 60, 500)
    feats['jitter'] = _safe(lambda: praat_call(
        point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
    feats['PPQ'] = _safe(lambda: praat_call(
        point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3))
    feats['shimmer'] = _safe(lambda: praat_call(
        [snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    feats['APQ'] = _safe(lambda: praat_call(
        [snd, point_process], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6))

    # ── NHR (from HNR via Harmonicity, cross-correlation method) ────────────
    try:
        harmonicity = snd.to_harmonicity_cc(minimum_pitch=60)
        hnr_vals = harmonicity.values[0]
        hnr_vals = hnr_vals[~np.isnan(hnr_vals)]
        hnr_vals = hnr_vals[hnr_vals > -200]  # drop undefined frames (-200 sentinel)
        nhr_vals = 10 ** (-hnr_vals / 10.0) if len(hnr_vals) else np.array([])
        feats['NHR_mean'] = _safe(lambda: np.mean(nhr_vals))
        feats['NHR_std']  = _safe(lambda: np.std(nhr_vals))
    except Exception:
        feats['NHR_mean'] = np.nan
        feats['NHR_std']  = np.nan

    # ── CPP (cepstral peak prominence, smoothed) ─────────────────────────────
    feats['CPP'] = _safe(lambda: praat_call(
        praat_call(snd, "To PowerCepstrogram", 60, 0.002, 5000, 50),
        "Get CPPS", "yes", 0.02, 0.0005, 60, 330, 0.05,
        "Parabolic", 0.001, 0, "Straight", "Robust"))

    # ── GNE ───────────────────────────────────────────────────────────────
    gne_mean, gne_std = _gne(audio, sr)
    feats['GNE_mean'] = gne_mean
    feats['GNE_std']  = gne_std

    # ── Energy ────────────────────────────────────────────────────────────
    rms = librosa.feature.rms(y=audio)[0]
    feats['log_energy_mean'] = _safe(lambda: np.mean(np.log(rms + 1e-8)))

    # ── MPT (longest continuous voiced run — proxy for max phonation time) ──
    segs = _voiced_segments(f0_arr, times)
    feats['MPT'] = _safe(lambda: max((e - s) for s, e in segs) if segs else duration_s)

    # ── VOT (onset-of-energy → onset-of-voicing latency, syllable-averaged
    #     proxy; most meaningful for DDK, computed generically elsewhere) ────
    onsets = _syllable_onsets(audio, sr)
    def _vot():
        if len(onsets) == 0 or len(segs) == 0:
            return np.nan
        lat = []
        for onset_t in onsets:
            nxt = [s for s, e in segs if s >= onset_t]
            if nxt:
                lat.append(min(nxt) - onset_t)
        return np.mean(lat) if lat else np.nan
    feats['VOT'] = _safe(_vot)

    # ── Intensity ─────────────────────────────────────────────────────────
    intensity = snd.to_intensity()
    ivals = intensity.values[0]
    ivals = ivals[~np.isnan(ivals)]
    feats['intensity_mean'] = _safe(lambda: np.mean(ivals))
    feats['intensity_std']  = _safe(lambda: np.std(ivals))

    # ── Syllable duration ────────────────────────────────────────────────
    def _syl_dur():
        if len(onsets) < 2:
            return duration_s
        return np.mean(np.diff(onsets))
    feats['syllable_duration_mean'] = _safe(_syl_dur)

    # ── MFCC (+ delta, delta2), mean-pooled over time ────────────────────
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)[1:13]   # drop c0, keep 1-12
    d1   = librosa.feature.delta(mfcc, order=1)
    d2   = librosa.feature.delta(mfcc, order=2)
    for i in range(12):
        feats[f'MFCC_{i+1}']     = float(np.mean(mfcc[i]))
        feats[f'MFCC_{i+1}_d1']  = float(np.mean(d1[i]))
        feats[f'MFCC_{i+1}_d2']  = float(np.mean(d2[i]))

    # ── Formants F1, F2 (mean over voiced frames) ────────────────────────
    try:
        formant = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5500)
        f1s, f2s = [], []
        for t in times[f0_arr > 0]:
            f1 = praat_call(formant, "Get value at time", 1, t, 'Hertz', 'Linear')
            f2 = praat_call(formant, "Get value at time", 2, t, 'Hertz', 'Linear')
            if f1 and not np.isnan(f1): f1s.append(f1)
            if f2 and not np.isnan(f2): f2s.append(f2)
        feats['F1'] = float(np.mean(f1s)) if f1s else np.nan
        feats['F2'] = float(np.mean(f2s)) if f2s else np.nan
    except Exception:
        feats['F1'], feats['F2'] = np.nan, np.nan

    # ── DDK-specific extras ───────────────────────────────────────────────
    if task == 'ddk':
        n_pauses, dur_s = _pauses(audio, sr)
        feats['pause_rate'] = n_pauses / dur_s if dur_s > 0 else np.nan
        feats['DDK_rate']   = len(onsets) / dur_s if dur_s > 0 else np.nan
        if len(onsets) >= 3:
            ioi = np.diff(onsets)
            feats['DDK_regularity'] = float(np.std(ioi) / (np.mean(ioi) + 1e-8))
        else:
            feats['DDK_regularity'] = np.nan

    return feats


# ══════════════════════════════════════════════════════════════════════════════
# CACHE
# ══════════════════════════════════════════════════════════════════════════════

def cache_path(task):
    p = CACHE_DIR / task
    p.mkdir(parents=True, exist_ok=True)
    return p

def is_cached(task):
    return (cache_path(task) / 'X.npy').exists()

def save_cache(task, X, y, pids, feature_names):
    p = cache_path(task)
    np.save(p / 'X.npy', X)
    np.save(p / 'y.npy', y)
    np.save(p / 'pids.npy', np.array(pids, dtype=object))
    np.save(p / 'feature_names.npy', np.array(feature_names, dtype=object))
    n_nan = np.isnan(X).sum()
    print(f'  Saved  shape={X.shape}  NaNs={n_nan} ({100*n_nan/X.size:.2f}%)  -> {p}')


# ══════════════════════════════════════════════════════════════════════════════
# EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_task(task, patient_data, labels, force=False):
    if is_cached(task) and not force:
        print(f'Already cached for task={task} — use --force to re-extract.')
        return

    n_reps  = TASKS[task]['n_reps']
    names   = feature_names_for_task(task)
    n_feats = len(names)
    pids    = sorted(patient_data.keys())

    print(f'\nFeature families for task={task}: {n_feats} features')
    for sys_name, feats in SUBSYSTEMS.items():
        print(f'  {sys_name:<28} {len(feats)} features')
    if task == 'ddk':
        print(f'  {"DDK Timing":<28} {len(DDK_EXTRA_FEATURES)} features')

    all_X, all_y, kept_pids = [], [], []
    for pid in tqdm(pids, desc=f'baseline/{task}'):
        reps = patient_data[pid]
        if len(reps) != n_reps:
            continue
        rep_feats = []
        ok = True
        for audio in reps:
            try:
                fd = extract_handcrafted_features(audio, SR, task)
                rep_feats.append([fd[n] for n in names])
            except Exception as e:
                print(f'  WARN: extraction failed for {pid}: {e}')
                ok = False
                break
        if not ok:
            continue
        all_X.append(rep_feats)
        all_y.append(labels[pid])
        kept_pids.append(pid)

    X = np.array(all_X, dtype=np.float32)          # (N, n_reps, n_feats)
    y = np.array(all_y)
    save_cache(task, X, y, kept_pids, names)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='vowel_a', choices=list(TASKS.keys()))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    print(f'\n{"#"*60}')
    print(f'  Handcrafted baseline extraction — task={args.task}')
    print(f'{"#"*60}\n')

    patient_data, labels = load_dataset(args.task)
    extract_task(args.task, patient_data, labels, force=args.force)

    print('\n✓ Baseline extraction complete.')
    print(f'  Cache: {CACHE_DIR / args.task}')
    print(f'  Next:  python step1_extract_baseline_task.py --task {args.task}')
