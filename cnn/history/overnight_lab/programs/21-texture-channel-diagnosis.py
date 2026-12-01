from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(21,__file__)
def texture(s):
    # Channel 5 is a small-scale diagonal-contrast filter. Remove its DC component
    # after pooling and threshold the remaining local contrast in unused channel 4.
    dc=s['conv1.weight'].sum((1,2,3));r=dc[5]/dc[3]
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,5].fill_(1/9)
    s['conv2.weight'][4,3].fill_(-float(r)/9)
    s['conv2.bias'][4]=-s['conv1.bias'][5]+r*s['conv1.bias'][3]-.08
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-diagonal-texture',texture,reason='Shape cues mostly reinforce existing top/shirt mistakes. Inspect a distinct local texture computation: first-layer channel 5 diagonal contrast, with its uniform-field brightness response removed algebraically, averaged locally and thresholded at 0.08. Reuse dead channel 4 with zero readout; no classifier fitting or feature selection sweep.')
out=it.probe(p,tag='texture-practice',split='all',keep=True)
ref=cached('i17-footwear-offset-practice');y=out['y'];pred=ref['z'].argmax(1);f=out['b'][:,4]
print('DISCONNECTED_LOGIT_MAX',float((out['z']-ref['z']).abs().max()))
groups=[(2,2),(2,4),(4,4),(4,2),(6,6),(6,4),(4,6),(6,2),(2,6),(0,6),(6,0)]
report={}
signal=f[:,1:4,1:4].mean((1,2))
for c,predicted in groups:
    mask=(y==c)&(pred==predicted)
    report[f'{LABELS[c]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'interior_mean':float(signal[mask].mean()),'quartiles':signal[mask].quantile(torch.tensor([.25,.5,.75])).tolist(),'map':f[mask].mean(0).tolist()}
for c in range(10):report[LABELS[c]]={'count':int((y==c).sum()),'interior_mean':float(signal[y==c].mean()),'map':f[y==c].mean(0).tolist()}
write('diagnostics/i21-texture.json',report);print('TEXTURE',json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='map'} for k,v in report.items()}))
fig,ax=plt.subplots(6,10,figsize=(15,10))
for row,(c,predicted) in enumerate([(6,4),(4,4),(2,4),(6,0),(0,0),(4,6)]):
    mask=(y==c)&(pred==predicted);ids=torch.where(mask)[0]
    ids=ids[signal[ids].argsort(descending=True)[:5]]
    for col,i in enumerate(ids):
        ax[row,2*col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1);ax[row,2*col].set_title(f'id {int(i)}, {float(signal[i]):.2f}',fontsize=7)
        ax[row,2*col+1].imshow(f[i],cmap='magma',vmin=0,vmax=.15)
    ax[row,0].set_ylabel(f'{LABELS[c]} as {LABELS[predicted]}\nhighest responses')
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i21-texture-examples.png',dpi=120);plt.close(fig)
it.finish(it.base,'Inspected a disconnected DC-corrected diagonal-texture feature. Population statistics and explicitly highest-response examples show whether it represents fabric detail or generic contours. No behavioral edit selected.')
write('research-state.json',{'iteration':21,'incumbent':'iter-21.pt','next':'Interpret texture responses on hard clothing confusions before authoring any readout. If it is mainly another contour detector, investigate finer pre-pooling texture instead.'})
