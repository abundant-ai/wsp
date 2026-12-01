"""Standalone scientific figure of the frozen editing-budget trajectory."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
r=json.loads((Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/long-run.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,split,title in zip(axes,['holdout','official_test'],['Reserved holdout · 5,000 images','Official test · 10,000 images']):
    s=r['splits'][split];budgets=[25,50,100,200]
    y=np.array([s['milestones'][str(m)]['gain_pp'] for m in budgets])
    ci=np.array([s['milestones'][str(m)]['ci95_pp'] for m in budgets])
    ax.errorbar(budgets,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='o-',capsize=4,color='#2457a6',label='Edited CNN, paired 95% interval')
    ax.scatter([0],[0],color='#2457a6',zorder=3)
    ax.axhline(0,color='#888888',lw=1,label=f'Starting CNN: {s["initial_pct"]:.2f}%')
    ax.axhline(s['reference_pct']-s['initial_pct'],color='#bf5b25',ls='--',label=f'Epoch-15 reference: {s["reference_pct"]:.2f}%')
    ax.set_title(title);ax.set_xticks([0,25,50,100,200]);ax.set_xlabel('Forward-batch budget')
    ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8,loc='upper left')
axes[0].set_ylabel('Accuracy gain over starting CNN (percentage points)')
fig.suptitle('Longer weight-editing run: 58 edited checkpoints, 200 GPU batches',fontsize=13)
fig.text(.5,.015,'One training seed. All milestone evaluations occurred after the complete run; intervals describe image-sample uncertainty.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.04,1,.94))
for ext in ['png','svg']:fig.savefig(ROOT/f'results/long-run-trajectory.{ext}',dpi=180)
