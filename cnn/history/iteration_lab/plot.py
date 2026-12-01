"""Plot frozen performance trajectories and actual per-iteration execution usage."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.loads(Path('results/iteration-run.json').read_text());xs=list(range(1,51))
fig,axes=plt.subplots(2,1,figsize=(10,8),gridspec_kw={'height_ratios':[2,1]},layout='constrained')
for split,label,color in [('official_test','Official test','#2563eb'),('holdout','Reserved holdout','#059669'),('confirmation','Reserved confirmation (1,000)','#b45309')]:
 d=r['splits'][split];axes[0].plot(xs,[d['iterations'][str(i)]['after_pct'] for i in xs],label=label,color=color)
 axes[0].axhline(d['reference_pct'],color=color,linestyle='--',alpha=.6,label=label+' epoch 15')
axes[0].set(ylabel='Accuracy (%)',title='50 iterations: frozen checkpoints evaluated only after editing',xlim=(1,50));axes[0].legend(fontsize=8,ncol=2);axes[0].grid(alpha=.2)
used=[r['freeze']['iterations'][str(i)]['batches'] for i in xs]
axes[1].bar(xs,used,color='#64748b');axes[1].axhline(100,color='#dc2626',linestyle='--',label='Per-iteration ceiling')
axes[1].set(xlabel='Iteration',ylabel='Forward batches',ylim=(0,110),xlim=(.5,50.5),title=f"{sum(used):,} / 5,000 batches used; 193 candidate checkpoints")
axes[1].legend(fontsize=8);fig.savefig('results/iteration-run-trajectory.png',dpi=160);fig.savefig('results/iteration-run-trajectory.svg')
