import torch
from lab import mark,state
mark(25,'c02-shirt-strong.pt','Highest accuracy on the separate 1500-example practice check (83.60%); 9 candidates screened.')
d=torch.load('diagnostics/baseline.pt',weights_only=True)
pieces=[torch.load('diagnostics/c02-shirt-strong-'+s+'.pt',weights_only=True) for s in ['screen','confirm']]
z=torch.empty(2000,10)
for p in pieces:z[p['indices']]=p['logits']
y=d['y'];pred=z.argmax(1)
print('current_confusion',torch.bincount(y*10+pred,minlength=100).view(10,10).tolist())
x=torch.load('practice.pt',weights_only=True)['x'];b=d['conv2'];w=state()['head.weight'].view(10,16,5,5)
print('channel_correlations_with_intensity',torch.corrcoef(torch.cat([b.mean((2,3)).T,x.mean((1,2,3))[None]],0))[-1,:16].tolist())
for rival in [0,2,4]:
    cc=(b*(w[6]-w[rival])).sum((2,3))
    for label,m in [('shirtwrong',(y==6)&(pred==rival)),('shirtright',(y==6)&(pred==6)),('rivalright',(y==rival)&(pred==rival))]:
        print(rival,label,int(m.sum()),'channel_contributions',cc[m].mean(0).tolist())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(5,8,figsize=(14,9))
for row,(true,wrong) in enumerate([(6,0),(6,2),(6,4),(0,3),(4,6)]):
    ids=((y==true)&(pred==wrong)).nonzero().flatten()[:8]
    for ax,i in zip(axes[row],ids):
        ax.imshow(x[i,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{int(i)} y{true} p{wrong}',fontsize=9);ax.axis('off')
fig.tight_layout();fig.savefig('milestone25-errors.png',dpi=120);plt.close(fig)
