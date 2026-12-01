from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(26,__file__)
candidate='i25-disconnected-edge-inhibited-valley.pt'
out=it.probe(candidate,tag='inhibited-valley-practice',split='all',keep=True)
ref=cached('i17-footwear-offset-practice');control=cached('i23-current-consolidation-practice');old=cached('i09-fine-valley-practice')
print('DISCONNECTED_LOGIT_MAX',float((out['z']-control['z']).abs().max()))
y=out['y'];pred=ref['z'].argmax(1);f=out['b'][:,4];g=old['b'][:,4]
groups=[(1,1),(1,3),(3,3),(3,1),(4,2),(6,2),(2,2),(6,4)]
report={}
for c,p in groups:
    mask=(y==c)&(pred==p)
    low=f[mask,2:5,2].mean(1);mid=f[mask,1:4,2].mean(1)
    report[f'{LABELS[c]}_as_{LABELS[p]}']={'count':int(mask.sum()),'old_lower_mean':float(g[mask,2:5,2].mean()),'new_lower_mean':float(low.mean()),'new_lower_quartiles':low.quantile(torch.tensor([.25,.5,.75])).tolist(),'old_center_mean':float(g[mask,1:4,2].mean()),'new_center_mean':float(mid.mean()),'map':f[mask].mean(0).tolist()}
for c in range(10):report[LABELS[c]]={'lower_mean':float(f[y==c,2:5,2].mean()),'center_mean':float(f[y==c,1:4,2].mean()),'map':f[y==c].mean(0).tolist()}
write('diagnostics/i26-inhibited-valley.json',report);print('NATURAL_VALLEY',json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='map'} for k,v in report.items()}))
fig,ax=plt.subplots(8,9,figsize=(15,12))
for row,(c,p) in enumerate(groups):
    for col,i in enumerate(torch.where((y==c)&(pred==p))[0][:3]):
        ax[row,3*col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1);ax[row,3*col].set_title(f'id {int(i)}',fontsize=7)
        ax[row,3*col+1].imshow(g[i],cmap='magma',vmin=0,vmax=.3);ax[row,3*col+1].set_title('old valley',fontsize=7)
        ax[row,3*col+2].imshow(f[i],cmap='magma',vmin=0,vmax=.1);ax[row,3*col+2].set_title('inhibited',fontsize=7)
    ax[row,0].set_ylabel(f'{LABELS[c]} as {LABELS[p]}')
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i26-natural-valley-examples.png',dpi=120);plt.close(fig)
it.finish(it.base,'After synthetic validation, inspected the edge-inhibited valley on natural garments. Compared against old valley maps and the matched consolidation-only logits. No classifier readout selected yet.')
write('research-state.json',{'iteration':26,'incumbent':'iter-26.pt','next':'Use natural-image responses to decide whether edge inhibition warrants a new trouser-gap or placket readout; distinguish synthetic selectivity from actual classification utility.'})
