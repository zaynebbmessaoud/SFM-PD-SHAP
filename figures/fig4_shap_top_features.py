"""
Figure 4 -- ten acoustic features carrying the largest share of SHAP mass.

    python figures/fig4_shap_top_features.py [--results $PD_BASE_DIR/results_cv] [--out figures_out]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_cv import CV_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=str(CV_DIR), help='results_cv folder written by the pipeline')
ap.add_argument('--out', default='figures_out', help='output folder for PDF/PNG files')
_a = ap.parse_args()
R, OUT = _a.results, _a.out
Path(OUT).mkdir(parents=True, exist_ok=True)

import re, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
N = 10
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.edgecolor': '#52514e',
    'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#0b0b0b',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.grid.axis': 'x',
    'grid.color': '#e6e5e0', 'grid.linewidth': 0.5, 'axes.axisbelow': True})
TASKS = [('vowel_a', 'Sustained vowel /a/'), ('ddk', 'DDK /pa-ta-ka/'), ('sentence', 'Sentence reading')]
SYS = [('SFM_selected', 'Selected SFM system\n(mapped to acoustic features)'),
       ('baseline_taskspecific_selected', 'Task-specific features\n(direct SHAP)')]
COL = {'Respiration & Phonation': '#2a78d6', 'Prosody & Speech Timing': '#eb6834', 'Articulation': '#1baf7a'}
LAB = {'Respiration & Phonation': 'Respiration & Phonation', 'Prosody & Speech Timing': 'Prosody & Speech Timing',
       'Articulation': 'Articulation'}

def nice(f):
    fixed = {'log_energy_mean': 'Log-energy', 'intensity_mean': 'Intensity (mean)', 'intensity_std': 'Intensity (SD)',
             'F0_mean': '$F_0$ (mean)', 'F0_std_hz': '$F_0$ (SD)', 'F0_var_semitones': '$F_0$ variability (st)',
             'HNR_mean': 'HNR (mean)', 'HNR_std': 'HNR (SD)', 'GNE_mean': 'GNE (mean)', 'GNE_std': 'GNE (SD)',
             'pause_rate': 'Pause rate', 'unvoiced_rate': 'Unvoiced rate', 'jitter': 'Jitter', 'shimmer': 'Shimmer'}
    if f in fixed: return fixed[f]
    m = re.fullmatch(r'MFCC_(\d+)(?:_d(\d))?', f)
    if m:
        return {None: '', '1': r'$\Delta$', '2': r'$\Delta\Delta$'}[m.group(2)] + f'MFCC-{m.group(1)}'
    return f

fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))
for j, (t, title) in enumerate(TASKS):
    f = pd.read_csv(f'{R}/{t}/shap/features_{t}.csv')
    for i, (cfg, slab) in enumerate(SYS):
        ax = axs[i, j]
        g = f[f.config == cfg].sort_values('mass_mean', ascending=False).head(N).iloc[::-1]
        y = np.arange(len(g))
        ax.barh(y, g.mass_mean, height=0.7, color=[COL[s] for s in g.subsystem], edgecolor='white', linewidth=0.8)
        ax.errorbar(g.mass_mean, y, xerr=[np.zeros(len(g)), g.mass_sd], fmt='none', ecolor='#888780', elinewidth=0.6, capsize=0)
        ax.set_yticks(y); ax.set_yticklabels([nice(x) for x in g.feature], fontsize=7)
        ax.tick_params(axis='y', length=0)
        ax.set_xlim(0, 26)
        if i == 0: ax.set_title(title, fontsize=8.5, color='#0b0b0b')
fig.supxlabel('Share of SHAP mass (%), mean over the 10 outer folds (whisker: + 1 SD)', fontsize=7.5, y=0.075)
fig.legend(handles=[Patch(color=COL[k], label=LAB[k]) for k in COL], loc='lower center', ncol=3, frameon=False,
           fontsize=7.2, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0.05, 0.08, 1, 1), h_pad=1.6, w_pad=1.2)
for i, (_, slab) in enumerate(SYS):
    b = axs[i, 0].get_position()
    fig.text(0.005, (b.y0 + b.y1) / 2, slab, rotation=90, ha='left', va='center', fontsize=7.5, color='#0b0b0b')
fig.savefig(f'{OUT}/fig_shap_top_features.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/fig_shap_top_features.png', dpi=130, bbox_inches='tight')
print('ok')
