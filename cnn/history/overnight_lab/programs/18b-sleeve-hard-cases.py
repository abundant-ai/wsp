"""Statistics and visual inspection of existing activations; no new model scoring."""
from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

check_open()
out=cached('i18-sleeve-ending-practice');data=torch.load('practice.pt',weights_only=True)
f=out['b'][:,4];y=out['y'];pred=out['z'].argmax(1)
groups=[(0,0),(0,6),(6,0),(6,6),(0,3),(3,0)]
report={}
fig,ax=plt.subplots(6,10,figsize=(15,10))
for row,(c,p) in enumerate(groups):
    mask=(y==c)&(pred==p);signal=f[mask,1:3][:,:,[0,4]].mean((1,2))
    name=f'{LABELS[c]}_as_{LABELS[p]}'
    report[name]={'count':int(mask.sum()),'mean':float(signal.mean()),'quartiles':signal.quantile(torch.tensor([.25,.5,.75])).tolist()}
    for col,i in enumerate(torch.where(mask)[0][:5]):
        ax[row,2*col].imshow(data['x'][i,0],cmap='gray',vmin=0,vmax=1);ax[row,2*col].set_title(f'id {int(i)}',fontsize=7)
        ax[row,2*col+1].imshow(f[i],cmap='magma',vmin=0,vmax=.4)
    ax[row,0].set_ylabel(name)
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i18b-hard-sleeves.png',dpi=120);plt.close(fig)
write('diagnostics/i18b-hard-sleeves.json',report);print('HARD_SLEEVES',json.dumps(report))
log=read('analysis-ledger.json') if Path('analysis-ledger.json').exists() else []
log.append({'at_unix':time.time(),'source':__file__,'source_hash':sha(__file__),'input':'cache/i18-sleeve-ending-practice.pt','input_hash':sha('cache/i18-sleeve-ending-practice.pt'),'kind':'cached statistics and visualization only','new_model_evaluations':0})
write('analysis-ledger.json',log)
