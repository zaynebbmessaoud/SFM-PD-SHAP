"""
Figure 2 -- BA of each representation with the four classifiers (cross-classifier CoV).

    python figures/fig2_classifier_sensitivity.py [--results $PD_BASE_DIR/results_cv] [--out figures_out]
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
ROWS=[('wav2vec2-base','Wav2Vec2-Base'),('wav2vec2-large','Wav2Vec2-Large'),('hubert-base','HuBERT-Base'),
      ('hubert-large','HuBERT-Large'),('wavlm-base','WavLM-Base'),('wavlm-large','WavLM-Large'),
      ('whisper-base','Whisper-Base'),('whisper-small','Whisper-Small'),('whisper-medium','Whisper-Medium'),
      ('baseline_taskspecific','Task-specific features'),('baseline_handcrafted','Generic feature set')]
CLF=[('ba_SVM_Linear','Linear SVM','#0072B2','o'),('ba_SVM_RBF','RBF-SVM','#E69F00','s'),
     ('ba_RF','Random Forest','#009E73','^'),('ba_XGBoost','XGBoost','#CC79A7','D')]
y=np.arange(len(ROWS))[::-1].astype(float); y[-2:]-=0.6   # gap before the acoustic baselines
fig,axs=plt.subplots(1,3,figsize=(7.2,3.6),sharey=True)
for ax,(t,title) in zip(axs,TASKS):
    c=pd.read_csv(f'{R}/{t}/cov_classifiers_{t}.csv').set_index('model')
    for yi,(m,_) in zip(y,ROWS):
        v=100*c.loc[m,[k for k,*_ in CLF]].to_numpy(float)
        ax.plot([v.min(),v.max()],[yi,yi],color='#b4b2a9',lw=2.2,solid_capstyle='round',zorder=1)
        for (k,lab,col,mk),vi in zip(CLF,v):
            ax.scatter(vi,yi,s=16,marker=mk,color=col,edgecolor='white',linewidth=0.5,zorder=3,label=lab)
        ax.text(1.0,yi,f'{c.loc[m,"ba_cov_pct_across_clf"]:.1f}',transform=ax.get_yaxis_transform(),
                ha='left',va='center',fontsize=6.5,color='#52514e')
    ax.axhline((y[-3]+y[-2])/2,color='#d3d1c7',lw=0.6)
    ax.set_title(title,fontsize=8.5,color='#0b0b0b'); ax.set_xlim(55,90)
    ax.text(1.0,y[0]+0.9,'CoV',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=6.5,color='#52514e')
axs[0].set_yticks(y); axs[0].set_yticklabels([n for _,n in ROWS]); axs[0].set_ylim(y[-1]-0.7,y[0]+1.3)
fig.supxlabel('Outer-fold BA (%)',fontsize=8,y=0.1)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h[:4],l[:4],loc='lower center',ncol=4,frameon=False,fontsize=7,bbox_to_anchor=(0.5,-0.02))
fig.tight_layout(rect=(0,0.1,1,1),w_pad=2.2)
fig.savefig(f'{OUT}/fig_classifier_sensitivity.pdf',bbox_inches='tight'); fig.savefig(f'{OUT}/fig_classifier_sensitivity.png',dpi=130,bbox_inches='tight')
