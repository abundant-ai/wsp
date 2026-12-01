"""Read cached errors and class-score contributions; no new forward passes."""
import json
import torch
from lab import state,render_channel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d=torch.load('diagnostics/baseline.pt',weights_only=True)
x=torch.load('practice.pt',weights_only=True)['x'];y=d['y'];z=d['logits'];pred=d['pred']
s=state();w=s['head.weight'].reshape(10,16,5,5);b=d['conv2']
for cls in range(10):
    other=z.clone();other[:,cls]=-torch.inf
    margin=z[:,cls]-other.max(1).values
    print('class',cls,'true_margin_quantiles',torch.quantile(margin[y==cls],torch.tensor([.1,.25,.5,.75,.9])).tolist(),
          'predicted_count',int((pred==cls).sum()))
print('conv2_zero_fraction',(b==0).float().mean((0,2,3)).tolist())
print('conv2_mean',b.mean((0,2,3)).tolist())
for rival in [0,2,4]:
    contribution=(b*(w[6]-w[rival])).sum((2,3))
    for label,mask in [('shirt_wrong',(y==6)&(pred==rival)),('shirt_right',(y==6)&(pred==6)),('rival_right',(y==rival)&(pred==rival))]:
        print('shirt_vs',rival,label,'n',int(mask.sum()),'channel_contribution',contribution[mask].mean(0).tolist())
fig,axes=plt.subplots(4,8,figsize=(14,8))
wrong=((y==6)&(pred!=6)).nonzero().flatten()
correct=((y==6)&(pred==6)).nonzero().flatten()
for row,ids in enumerate([wrong[:8],wrong[40:48],correct[:8],((y==4)&(pred==2)).nonzero().flatten()[:8]]):
    for ax,i in zip(axes[row],ids):
        ax.imshow(x[i,0],cmap='gray',vmin=0,vmax=1)
        ax.set_title(f'{int(i)} y{int(y[i])} p{int(pred[i])}',fontsize=9);ax.axis('off')
fig.tight_layout();fig.savefig('diagnostic-examples.png',dpi=120);plt.close(fig)
for c in [0,2,7,11]:render_channel('initial.pt','baseline','conv2',c,f'channel-{c}.png')
