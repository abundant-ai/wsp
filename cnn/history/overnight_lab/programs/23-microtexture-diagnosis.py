from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(23,__file__)
def consolidate(s):
    dc=s['conv1.weight'].sum((1,2,3));r=dc[2]/dc[3]
    offset=s['conv1.bias'][2]-r*s['conv1.bias'][3];old=s['conv2.weight'][:,2].clone()
    s['conv2.weight'][:,3]+=r*old;s['conv2.bias']+=offset*old.sum((1,2));s['conv2.weight'][:,2].zero_()
p0=it.edit('current-consolidation',consolidate,reason='Reestablish the previously measured channel-2/3 consolidation under the current five-bias incumbent, as a matched control for a distinct fine-texture detector.')
control=it.probe(p0,tag='current-consolidation-practice',split='all',cache='i01-baseline',keep=True)
def microtexture(s):
    # Separable second differences in both image axes. Uniform fields and pure
    # horizontal/vertical stripe interiors cancel; two-dimensional small detail remains.
    s['conv1.weight'][2,0]=torch.tensor([[1.,-2.,1.],[-2.,4.,-2.],[1.,-2.,1.]])/8
    s['conv1.bias'][2]=-.03
    s['conv2.weight'][4].zero_();s['conv2.weight'][4,2].fill_(1/9);s['conv2.bias'][4]=-.02
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-microtexture',microtexture,base=p0,reason='The prior texture cue responds to logos and broad zigzag stripes as well as shirts. Inspect a finer two-dimensional contrast computation before pooling: a hand-coded product of horizontal and vertical second differences, followed by local averaging. Keep output disconnected and compare against consolidation-only.')
out=it.probe(p,tag='microtexture-practice',split='all',keep=True)
ref=cached('i17-footwear-offset-practice');y=out['y'];pred=ref['z'].argmax(1);f=out['b'][:,4];signal=f[:,1:4,1:4].mean((1,2))
print('DISCONNECTED_LOGIT_MAX',float((out['z']-control['z']).abs().max()))
groups=[(6,4),(4,4),(6,2),(2,2),(6,0),(0,0),(2,4),(4,6)]
report={}
for c,predicted in groups:
    mask=(y==c)&(pred==predicted)
    report[f'{LABELS[c]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'interior_mean':float(signal[mask].mean()),'quartiles':signal[mask].quantile(torch.tensor([.25,.5,.75])).tolist(),'map':f[mask].mean(0).tolist()}
for c in range(10):report[LABELS[c]]={'interior_mean':float(signal[y==c].mean()),'map':f[y==c].mean(0).tolist()}
write('diagnostics/i23-microtexture.json',report);print('MICROTEXTURE',json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='map'} for k,v in report.items()}))
fig,ax=plt.subplots(6,10,figsize=(15,10))
for row,(c,predicted) in enumerate(groups[:6]):
    ids=torch.where((y==c)&(pred==predicted))[0];ids=ids[signal[ids].argsort(descending=True)[:5]]
    for col,i in enumerate(ids):
        ax[row,2*col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1);ax[row,2*col].set_title(f'{int(i)}, {float(signal[i]):.3f}',fontsize=7)
        ax[row,2*col+1].imshow(f[i],cmap='magma',vmin=0,vmax=.1)
    ax[row,0].set_ylabel(f'{LABELS[c]} as {LABELS[predicted]}\nhighest responses')
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i23-microtexture-examples.png',dpi=120);plt.close(fig)
it.finish(it.base,'Matched consolidation control plus a disconnected pre-pooling two-dimensional microtexture detector. No new classifier readout or incumbent change; inspect semantic specificity and the consolidation cost before proceeding.')
write('research-state.json',{'iteration':23,'incumbent':'iter-23.pt','next':'Inspect whether finer two-dimensional texture separates the actual mistakes better than generic contrast. Source replay passed bit-for-bit for all 15 candidates through iteration 22.'})
