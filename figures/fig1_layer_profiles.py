"""
Figure 1 -- outer-fold BA as a function of relative layer depth (9 SFMs, 3 tasks).

    python figures/fig1_layer_profiles.py [--results $PD_BASE_DIR/results_cv] [--out figures_out]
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

import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.edgecolor':'#52514e','axes.labelcolor':'#0b0b0b',
    'xtick.color':'#52514e','ytick.color':'#52514e','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
    'grid.color':'#e6e5e0','grid.linewidth':0.5,'axes.axisbelow':True})
TASKS=[('vowel_a','Sustained vowel /a/'),('ddk','DDK /pa-ta-ka/'),('sentence','Sentence reading')]
FAM={'wav2vec2':'#2a78d6','hubert':'#eb6834','wavlm':'#1baf7a','whisper':'#eda100'}
STY={'base':':','small':(0,(4,1.5)),'medium':(0,(7,1.5,1.2,1.5)),'large':'-'}
MK={'base':'o','small':'o','medium':'s','large':'o'}
NICE={'wav2vec2':'Wav2Vec2','hubert':'HuBERT','wavlm':'WavLM','whisper':'Whisper'}
models=['wav2vec2-base','wav2vec2-large','hubert-base','hubert-large','wavlm-base','wavlm-large','whisper-base','whisper-small','whisper-medium']
NL={'wav2vec2-base':12,'wav2vec2-large':24,'hubert-base':12,'hubert-large':24,'wavlm-base':12,'wavlm-large':24,'whisper-base':6,'whisper-small':12,'whisper-medium':24}
# ---- Figure 1: layer profiles
fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),sharey=True)
for ax,(t,title) in zip(axs,TASKS):
    lp=pd.read_csv(f'{R}/{t}/layer_profile_{t}.csv')
    for m in models:
        g=lp[lp.model==m].groupby('layer').ba_fold_mean.mean()
        fam,size=m.split('-')
        ax.plot(g.index/NL[m],100*g.values,ls=STY[size],color=FAM[fam],lw=1.4,marker=MK[size],ms=2.8 if size=='medium' else 2.5,label=f'{NICE[fam]}-{size.capitalize()}')
    c=pd.read_csv(f'{R}/{t}/cov_classifiers_{t}.csv').set_index('model')
    b=100*c.loc['baseline_taskspecific','ba_mean_across_clf']
    ax.axhline(b,color='#52514e',lw=1,ls=(0,(4,2)),label='Task-specific features')
    ax.set_title(title,fontsize=8.5,color='#0b0b0b')
    ax.set_xlim(-0.03,1.03)
axs[0].set_ylabel('Outer-fold BA (%)')
h,l=axs[0].get_legend_handles_labels()
fig.supxlabel('Relative layer depth $d = l/L_m$',fontsize=8,y=0.15)
fig.legend(h,l,loc='lower center',ncol=5,frameon=False,fontsize=6.8,handlelength=3.2,bbox_to_anchor=(0.5,-0.02))
fig.tight_layout(rect=(0,0.16,1,1)); fig.savefig(f'{OUT}/fig_layer_profiles_cv.pdf',bbox_inches='tight'); fig.savefig(f'{OUT}/fig_layer_profiles_cv.png',dpi=130,bbox_inches='tight')
print('saved', f'{OUT}/fig_layer_profiles_cv.pdf')
