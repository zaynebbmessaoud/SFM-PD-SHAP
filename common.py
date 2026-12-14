"""
common.py -- shared configuration for the PD speech-foundation-model pipeline.

Tasks   : vowel_a (3 recordings/speaker), ddk (/pa-ta-ka/), sentence ("Los libros nuevos...")
Models  : Wav2Vec2 / HuBERT / WavLM (Base, Large) and Whisper (Base, Small, Medium), all frozen.
Protocol: nested speaker-level cross-validation (see common_cv.py): stratified 10-fold outer CV
          over the 100 speakers, 5-fold inner CV over the 90 training speakers of each outer
          fold for layer / classifier / model selection, seed 42; no hyper-parameter tuning.
"""
import os
import re
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- paths
BASE_DIR    = Path(os.environ.get('PD_BASE_DIR', '/kaggle/working/parkinson'))
CACHE_DIR   = BASE_DIR / 'cache'          # cache/<task>/<model>/layer_XXX/{X,y,pids}.npy
RESULTS_DIR = BASE_DIR / 'results'        # results/<task>/...
MODELS_DIR  = BASE_DIR / 'saved_models'   # saved_models/<task>/<model>/<clf>/
XAI_DIR     = BASE_DIR / 'xai_exports'    # xai_exports/<task>/<model>/<clf>/

# Local run: set PD_AUDIO_DIR to a folder holding a-data/, pataka/ and loslibros/ (same layout
# as PC-GITA). Unset -> the same folders are searched under /kaggle/input.
_AUDIO = os.environ.get('PD_AUDIO_DIR')
if _AUDIO:
    _A_DATA   = Path(_AUDIO) / 'a-data'
    _DDK_ROOT = Path(_AUDIO) / 'pataka' / 'sin normalizar'
    _SEN_ROOT = Path(_AUDIO) / 'loslibros' / 'sin normalizar'
else:
    _A_DATA   = Path('/kaggle/input/a-data')
    _DDK_ROOT = Path('/kaggle/input/pataka/sin normalizar')
    _SEN_ROOT = Path('/kaggle/input/loslibros/sin normalizar')

    def _locate(default, marker):
        """Kaggle mounts datasets under different folders
        depending on the notebook: if the default path is missing, search for the folder that holds
        `marker` (e.g. 'HC')."""
        if default.exists() or not Path('/kaggle/input').exists():
            return default
        tail = default.parts[-2:] if default.name == 'sin normalizar' else default.parts[-1:]
        for p in sorted(Path('/kaggle/input').glob('**/' + '/'.join(tail))):
            if (p / marker).exists():
                print(f'[common] {default} not found -> using {p}')
                return p
        return default
    _A_DATA   = _locate(_A_DATA, 'A_control')
    _DDK_ROOT = _locate(_DDK_ROOT, 'HC')
    _SEN_ROOT = _locate(_SEN_ROOT, 'HC')

# --------------------------------------------------------------------------- constants
SR        = 16000
SEED      = 42
N_TEST    = 10      # held-out speakers (5 PD / 5 HC, stratified)
N_FOLDS   = 5       # inner CV folds over the 90 training speakers
T_MAX_CAP = 362     # frames kept per recording in the cache

# --------------------------------------------------------------------------- tasks
def _pid_vowel(stem):
    # AVPEPUDEA0001a1 -> AVPEPUDEA0001   (strip the repetition suffix a1/a2/a3)
    return re.sub(r'_?a\d$', '', stem)

def _pid_strip(suffix):
    return lambda stem: stem[:-len(suffix)] if stem.endswith(suffix) else stem

TASKS = {
    'vowel_a': {
        'dirs':   [(_A_DATA / 'A_control' / 'A', 0), (_A_DATA / 'A_path' / 'A', 1)],
        'n_reps': 3,
        'pid_fn': _pid_vowel,
    },
    'ddk': {
        'dirs':   [(_DDK_ROOT / 'HC', 0), (_DDK_ROOT / 'PD', 1)],
        'n_reps': 1,
        'pid_fn': _pid_strip('_pataka'),
    },
    'sentence': {
        # These two folders gave exactly 100 speakers (50 HC / 50 PD) in the runs.
        # A later script also listed 'HC_los que sobraron' / 'PD_los que sobraron';
        # verify what those contain before adding them (possible extra or duplicate speakers).
        'dirs':   [(_SEN_ROOT / 'HC', 0), (_SEN_ROOT / 'PD', 1)],
        'n_reps': 1,
        'pid_fn': _pid_strip('_loslibros'),
    },
}

# --------------------------------------------------------------------------- models
# n_layers = number of hidden states returned (embedding/CNN output + transformer blocks)
MODELS = {
    'wav2vec2-base':  {'hf_id': 'facebook/wav2vec2-base-960h',  'kind': 'ssl',     'dim': 768,  'n_layers': 13},
    'hubert-base':    {'hf_id': 'facebook/hubert-base-ls960',   'kind': 'ssl',     'dim': 768,  'n_layers': 13},
    'wavlm-base':     {'hf_id': 'microsoft/wavlm-base',         'kind': 'ssl',     'dim': 768,  'n_layers': 13},
    'whisper-base':   {'hf_id': 'openai/whisper-base',          'kind': 'whisper', 'dim': 512,  'n_layers': 7},
    'wav2vec2-large': {'hf_id': 'facebook/wav2vec2-large-960h', 'kind': 'ssl',     'dim': 1024, 'n_layers': 25},
    'hubert-large':   {'hf_id': 'facebook/hubert-large-ll60k',  'kind': 'ssl',     'dim': 1024, 'n_layers': 25},
    'wavlm-large':    {'hf_id': 'microsoft/wavlm-large',        'kind': 'ssl',     'dim': 1024, 'n_layers': 25},
    'whisper-small':  {'hf_id': 'openai/whisper-small',         'kind': 'whisper', 'dim': 768,  'n_layers': 13},
    # Whisper-Medium encoder = 24 layers x 1024, the same depth/width as the SSL Large models
    'whisper-medium': {'hf_id': 'openai/whisper-medium',        'kind': 'whisper', 'dim': 1024, 'n_layers': 25},
}

LAYER_SWEEP = {
    'ssl_base':      [0, 1, 3, 6, 9, 12],
    'ssl_large':     [0, 3, 6, 9, 12, 18, 24],
    'whisper_base':  [0, 2, 4, 6],
    'whisper_small': [0, 3, 6, 9, 12],
    'whisper_medium': [0, 3, 6, 9, 12, 18, 24],      # same grid as the SSL Large models
}

def get_sweep_layers(model_key):
    if model_key.startswith('whisper'):
        layers = LAYER_SWEEP['whisper_' + model_key.split('-')[1]]
    else:
        layers = LAYER_SWEEP['ssl_large' if 'large' in model_key else 'ssl_base']
    assert layers[-1] == MODELS[model_key]['n_layers'] - 1, 'last layer must be in the sweep'
    return layers

