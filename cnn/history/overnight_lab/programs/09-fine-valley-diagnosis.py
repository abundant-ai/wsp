from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(9,__file__)
def fine_valley(s):
    # Capture a narrow dark vertical line before first max pooling can erase it.
    s['conv1.weight'][2,0]=torch.tensor([[.5,-1,.5]]*3)/3
    s['conv1.bias'][2]=-.03
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,2,:,1]=1/3
    s['conv2.bias'][4]=-.02
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-fine-valley',fine_valley,base='i08-consolidate-two-into-three.pt',reason='Coarse gap contrast is zero on the difficult trousers. After algebraically consolidating channel 2, detect a one-pixel dark valley before the first pool, then average only vertically in second-layer channel 4. Keep output disconnected to inspect actual behavior and distinguish feature benefit from consolidation cost.')
out=it.probe(p,tag='fine-valley-practice',split='all',keep=True)
prior=cached('i08-consolidated-practice');ref=cached('i03-coat-offset-practice')
print('DISCONNECTED_LOGIT_MAX',float((out['z']-prior['z']).abs().max()))
y=out['y'];pred=ref['z'].argmax(1);f=out['b'][:,4]
masks={'trouser_correct':(y==1)&(pred==1),'trouser_as_dress':(y==1)&(pred==3),'dress_correct':(y==3)&(pred==3),'dress_as_trouser':(y==3)&(pred==1),'pullover_as_coat':(y==2)&(pred==4),'coat_correct':(y==4)&(pred==4),'shirt_as_top':(y==6)&(pred==0),'shirt_as_coat':(y==6)&(pred==4)}
report={}
for name,mask in list(masks.items())+[(LABELS[c],y==c) for c in range(10)]:
    report[name]={'count':int(mask.sum()),'lower_center_mean':float(f[mask,2:5,2].mean()),'center_mean':float(f[mask,1:4,2].mean()),'side_mean':float(f[mask,1:4][:,:,[1,3]].mean()),'mean_map':f[mask].mean(0).tolist()}
write('diagnostics/i09-fine-valley.json',report);print('FINE_VALLEY',json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='mean_map'} for k,v in report.items()}))
fig,ax=plt.subplots(8,10,figsize=(15,12))
for row,(name,mask) in enumerate(masks.items()):
    ids=torch.where(mask)[0][:5]
    for col,i in enumerate(ids):
        ax[row,2*col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1)
        ax[row,2*col].set_title(f'id {int(i)}',fontsize=7)
        ax[row,2*col+1].imshow(f[i],cmap='magma',vmin=0,vmax=.2)
    ax[row,0].set_ylabel(name)
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i09-fine-valley-examples.png',dpi=120);plt.close(fig)
it.finish(it.base,'Fine valley detector inspected without an output readout. Its logits are checked against the consolidation-only branch, separating any new feature from consolidation effects. Incumbent preserved.')
write('research-state.json',{'iteration':9,'incumbent':'iter-09.pt','next':'Inspect fine valley responses on hard examples and, only if useful, specify a semantic readout; preserve consolidation-only comparison.'})
