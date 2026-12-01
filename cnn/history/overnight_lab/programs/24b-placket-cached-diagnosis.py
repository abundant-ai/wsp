"""Reinterpret a saved feature for a distinct semantic hypothesis; no new scoring."""
from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

check_open()
ref=cached('i17-footwear-offset-practice');fine=cached('i09-fine-valley-practice')
assert torch.equal(ref['ids'],fine['ids'])
data=torch.load('practice.pt',weights_only=True);y=ref['y'];pred=ref['z'].argmax(1);f=fine['b'][:,4]
groups=[(4,2),(6,2),(2,2),(2,4),(2,6),(0,6)]
report={};fig,ax=plt.subplots(6,10,figsize=(15,10))
for row,(c,p) in enumerate(groups):
    mask=(y==c)&(pred==p);center=f[mask,1:4,2].mean(1);lower=f[mask,2:5,2].mean(1)
    report[f'{LABELS[c]}_as_{LABELS[p]}']={'count':int(mask.sum()),'center_mean':float(center.mean()),'center_quartiles':center.quantile(torch.tensor([.25,.5,.75])).tolist(),'lower_mean':float(lower.mean()),'map':f[mask].mean(0).tolist()}
    for col,i in enumerate(torch.where(mask)[0][:5]):
        ax[row,2*col].imshow(data['x'][i,0],cmap='gray',vmin=0,vmax=1);ax[row,2*col].set_title(f'id {int(i)}',fontsize=7)
        ax[row,2*col+1].imshow(f[i],cmap='magma',vmin=0,vmax=.2)
    ax[row,0].set_ylabel(f'{LABELS[c]} as {LABELS[p]}')
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i24b-placket-examples.png',dpi=120);plt.close(fig)
write('diagnostics/i24b-placket.json',report);print('PLACKET',json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='map'} for k,v in report.items()}))
log=read('analysis-ledger.json') if Path('analysis-ledger.json').exists() else []
log.append({'at_unix':time.time(),'source':__file__,'source_hash':sha(__file__),'inputs':{p:sha(p) for p in ['cache/i17-footwear-offset-practice.pt','cache/i09-fine-valley-practice.pt']},'kind':'cached activation statistics with current incumbent predictions; no logits recomputed','new_model_evaluations':0})
write('analysis-ledger.json',log)
