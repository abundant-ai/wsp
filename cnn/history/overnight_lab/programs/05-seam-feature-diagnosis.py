from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(5,__file__)
def detector(s):
    # Opposite horizontal edge responses plus an analytically derived DC correction.
    # The correction cancels uniform-field response when the source ReLUs are active.
    dc=s['conv1.weight'].sum((1,2,3));ratio=(dc[1]+dc[6])/dc[3]
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,1].fill_(1/9)
    s['conv2.weight'][4,6].fill_(1/9)
    s['conv2.weight'][4,3].fill_(-float(ratio)/9)
    s['conv2.bias'][4]=-s['conv1.bias'][1]-s['conv1.bias'][6]+ratio*s['conv1.bias'][3]-.1
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-edge-density',detector,reason='Dead second-layer channel 4 can expose fine vertical detail without disturbing logits. Combine opposite horizontal edge channels 1 and 6, analytically cancel their uniform-field DC gain using brightness channel 3, average locally, and threshold at 0.1. All downstream weights are zero for diagnosis.')
out=it.probe(p,tag='edge-density-practice',split='all',keep=True)
ref=cached('i03-coat-offset-practice')
print('UNCHANGED_LOGITS_MAX',float((out['z']-ref['z']).abs().max()))
f=out['b'][:,4];y=out['y'];pred=ref['z'].argmax(1)
report={}
for c in range(10):
    mask=y==c
    report[LABELS[c]]={'center':float(f[mask,1:4,2].mean()),'side':float(f[mask,1:4][:,:,[1,3]].mean()),'map':f[mask].mean(0).tolist()}
for c,predicted in [(2,2),(2,4),(4,4),(4,2),(6,6),(6,4),(6,0),(0,0)]:
    mask=(y==c)&(pred==predicted)
    report[f'{LABELS[c]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'center':float(f[mask,1:4,2].mean()),'side':float(f[mask,1:4][:,:,[1,3]].mean()),'map':f[mask].mean(0).tolist()}
print('FEATURE',json.dumps(report));write('diagnostics/i05-feature.json',report)
fig,ax=plt.subplots(6,12,figsize=(18,10))
for row,(c,predicted) in enumerate([(2,2),(2,4),(4,4),(4,2),(6,6),(6,4)]):
    ids=torch.where((y==c)&(pred==predicted))[0][:6]
    for col,i in enumerate(ids):
        ax[row,2*col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1)
        ax[row,2*col].set_title(f'id {int(i)}',fontsize=7)
        ax[row,2*col+1].imshow(f[i],cmap='magma',vmin=0,vmax=.4)
    ax[row,0].set_ylabel(f'{LABELS[c]}\nas {LABELS[predicted]}')
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i05-feature-examples.png',dpi=120);plt.close(fig)
it.finish(it.base,'Inspected a disconnected manually specified vertical-detail detector in dead channel 4; baseline logits are checked directly. This diagnostic is not selected as a behavioral edit.')
write('research-state.json',{'iteration':5,'incumbent':'iter-05.pt','next':'Inspect new feature activations, then decide whether a semantic readout is justified; no automatic coefficient fitting.'})
