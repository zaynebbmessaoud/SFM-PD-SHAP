"""
Figure 3 -- SHAP enrichment ratio per subsystem (selected SFM system vs task-specific features).

    python figures/fig3_shap_enrichment.py [--results $PD_BASE_DIR/results_cv] [--out figures_out]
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
# ---- Figure: SHAP enrichment
SUB=['Respiration & Phonation','Prosody & Speech Timing','Articulation']
fig,axs=plt.subplots(1,3,figsize=(7.2,2.3),sharex=True)
for ax,(t,title) in zip(axs,TASKS):
    s=pd.read_csv(f'{R}/{t}/shap/subsystems_{t}.csv'); s=s[s.enrichment.notna()]
    y=np.arange(3)
    for k,(cfg,col,lab,off) in enumerate([('SFM_selected','#2a78d6','Selected SFM system',-0.19),('baseline_taskspecific_selected','#eb6834','Task-specific features',0.19)]):
        d=s[s.config==cfg].set_index('subsystem').reindex(SUB)
        ax.barh(y+off,d.enrichment,height=0.34,color=col,label=lab,edgecolor='white',linewidth=1)
        for yi,(e,p) in enumerate(zip(d.enrichment,d.p_enrich_holm)):
            ax.text(e+0.05,yi+off,f'×{e:.2f}'+(' *' if p<0.05 else ''),va='center',fontsize=6.5,color='#0b0b0b')
    ax.axvline(1,color='#52514e',lw=1)
    ax.set_yticks(y); ax.set_yticklabels(['Resp. & Phon.','Prosody & Timing','Articulation'] if t=='vowel_a' else [])
    ax.invert_yaxis(); ax.set_title(title,fontsize=8.5); ax.set_xlim(0,4.1)
    ax.grid(axis='y',visible=False)
h,l=axs[0].get_legend_handles_labels()
fig.supxlabel('SHAP enrichment ratio; * Holm-adjusted p < 0.05',fontsize=7.5,y=0.1)
fig.legend(h,l,loc='lower center',ncol=2,frameon=False,fontsize=7,bbox_to_anchor=(0.5,-0.03))
fig.tight_layout(rect=(0,0.14,1,1)); fig.savefig(f'{OUT}/fig_shap_enrichment.pdf',bbox_inches='tight'); fig.savefig(f'{OUT}/fig_shap_enrichment.png',dpi=130,bbox_inches='tight')
print('saved', f'{OUT}/fig_shap_enrichment.pdf')