"""
step1_extract.py -- extract and cache hidden states of ONE frozen model for ONE task.

    python step1_extract.py --model whisper-small --task vowel_a
    python step1_extract.py --model hubert-base   --task ddk
    python step1_extract.py --model wavlm-large   --task sentence [--force]

Cache: cache/<task>/<model>/layer_XXX/{X.npy (N, reps, T, D), y.npy, pids.npy}
"""
import argparse, gc, os
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm import tqdm

from common import (BASE_DIR, CACHE_DIR, MODELS, SR, T_MAX_CAP, TASKS,
                    get_sweep_layers)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_dataset(task):
    cfg = TASKS[task]
    patient_audio, labels = defaultdict(list), {}
    for folder, label in cfg['dirs']:
        if not folder.exists():
            print(f'WARNING: {folder} missing -- skipped')
            continue
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith('.wav'):
                continue
            pid = cfg['pid_fn'](Path(fname).stem)
            audio, _ = librosa.load(str(folder / fname), sr=SR)
            patient_audio[pid].append(audio)
            if pid in labels and labels[pid] != label:
                print(f'WARNING: {pid} appears with conflicting labels')
            labels[pid] = label
    bad = {p: len(v) for p, v in patient_audio.items() if len(v) != cfg['n_reps']}
    if bad:
        print(f'WARNING: speakers without {cfg["n_reps"]} recording(s) (skipped): {bad}')
    n_hc = sum(v == 0 for v in labels.values())
    print(f'Task={task}: {len(patient_audio)} speakers (HC={n_hc}, PD={len(labels) - n_hc})')
    if not patient_audio:
        raise SystemExit(f'No audio found for task={task}. Folders searched: '
                         f'{[str(f) for f, _ in cfg["dirs"]]}. Attach the audio dataset to the '
                         f'notebook, or set PD_AUDIO_DIR to a folder holding a-data/, pataka/, loslibros/.')
    return dict(patient_audio), labels


def load_model(model_key):
    cfg = MODELS[model_key]
    print(f'Loading {model_key} ({cfg["hf_id"]})')
    if cfg['kind'] == 'ssl':
        from transformers import AutoFeatureExtractor, AutoModel
        proc = AutoFeatureExtractor.from_pretrained(cfg['hf_id'])
        model = AutoModel.from_pretrained(cfg['hf_id'], output_hidden_states=True)
    else:
        from transformers import WhisperProcessor, WhisperModel
        proc = WhisperProcessor.from_pretrained(cfg['hf_id'])
        model = WhisperModel.from_pretrained(cfg['hf_id'])
    return model.to(DEVICE).eval(), proc


@torch.no_grad()
def hidden_states(model, proc, kind, audio):
    inputs = proc(audio, sampling_rate=SR, return_tensors='pt')
    if kind == 'ssl':
        out = model(inputs.input_values.to(DEVICE), output_hidden_states=True)
        hs = out.hidden_states
    else:   # Whisper: encoder only
        enc = model.encoder(inputs['input_features'].to(DEVICE),
                            output_hidden_states=True, return_dict=True)
        hs = enc.hidden_states
    return [h.squeeze(0)[:T_MAX_CAP].cpu().numpy() for h in hs]


def layer_dir(task, model_key, layer):
    p = CACHE_DIR / task / model_key / f'layer_{layer:03d}'
    p.mkdir(parents=True, exist_ok=True)
    return p


def extract(task, model_key, force=False):
    layers = get_sweep_layers(model_key)
    n_reps = TASKS[task]['n_reps']
    pending = [l for l in layers if force or not (layer_dir(task, model_key, l) / 'X.npy').exists()]
    patient_audio, labels = load_dataset(task)
    pids = sorted(p for p, a in patient_audio.items() if len(a) == n_reps)
    y_all = np.array([labels[p] for p in pids])

    if pending:
        kind = MODELS[model_key]['kind']
        model, proc = load_model(model_key)
        # one forward pass per recording, keep all needed layers (avoids re-running the model per layer)
        feats = {l: [] for l in pending}
        for pid in tqdm(pids, desc=f'{model_key}/{task}'):
            per_rep = [hidden_states(model, proc, kind, a) for a in patient_audio[pid]]
            for l in pending:
                feats[l].append([hs[l] for hs in per_rep])
        for l in pending:
            T = min(max(e.shape[0] for reps in feats[l] for e in reps), T_MAX_CAP)
            D = feats[l][0][0].shape[1]
            X = np.zeros((len(pids), n_reps, T, D), dtype=np.float32)
            for i, reps in enumerate(feats[l]):
                for r, e in enumerate(reps):
                    t = min(e.shape[0], T)
                    X[i, r, :t] = e[:t]
            d = layer_dir(task, model_key, l)
            np.save(d / 'X.npy', X); np.save(d / 'y.npy', y_all)
            np.save(d / 'pids.npy', np.array(pids, dtype=object))
            print(f'  layer {l}: saved {X.shape}')
        del model; gc.collect(); torch.cuda.empty_cache()
    else:
        print('All layers already cached (use --force to re-extract).')



if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--task', default='vowel_a', choices=list(TASKS))
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    extract(a.task, a.model, a.force)
