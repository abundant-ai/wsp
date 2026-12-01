"""Inspect whether shirt errors are associated with garment brightness."""
import torch
from lab import state,render_channel
d=torch.load('diagnostics/baseline.pt',weights_only=True)
x=torch.load('practice.pt',weights_only=True)['x'];y=d['y'];z=d['logits'];p=d['pred'];b=d['conv2']
# Foreground brightness avoids background area dominating the diagnostic.
bright=x.sum((1,2,3))/(x>.1).sum((1,2,3)).clamp_min(1)
for cls in [0,2,4,6]:
    for label,m in [('correct',(y==cls)&(p==cls)),('wrong',(y==cls)&(p!=cls))]:
        print(cls,label,'n',int(m.sum()),'brightness',float(bright[m].mean()),'image_mean',float(x[m].mean()))
        print('channel_means',b[m].mean((0,2,3)).tolist())
means=b.mean((2,3))
print('corr_channel_input_mean',torch.corrcoef(torch.cat([means.T,x.mean((1,2,3))[None]],0))[-1,:16].tolist())
w=state()['head.weight'].reshape(10,16,5,5)
print('shirt_head_spatial_sums',w[6].sum((1,2)).tolist())
print('shirt_vs_rivals_spatial_sums',(w[6]-w[[0,2,4]].mean(0)).sum((1,2)).tolist())
for c in [4,8,12]:render_channel('initial.pt','baseline','conv2',c,f'channel-{c}.png')
