from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(7,__file__)
def dark_gap(s):
    # Physical intensity contrast: brightness on both sides minus the center.
    dc=s['conv1.weight'][3].sum()
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,3]=torch.tensor([[.5,-1,.5]]*3)/(3*dc)
    s['conv2.bias'][4]=-.25
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-dark-gap',dark_gap,reason='The edge-density trouser cue confused narrow dresses with trousers. Test a different computation: side brightness minus central brightness, thresholded at 0.25 physical intensity, to reject weak single edges and emphasize an actual dark valley. Diagnostic only, no readout.')
out=it.probe(p,tag='dark-gap-practice',split='all',keep=True)
base=cached('i03-coat-offset-practice');edge=cached('i06-trouser-gap-practice')
pred=base['z'].argmax(1);y=base['y'];edgepred=edge['z'].argmax(1)
masks={
 'trouser_correct':(y==1)&(pred==1),
 'trouser_as_dress':(y==1)&(pred==3),
 'dress_correct':(y==3)&(pred==3),
 'dress_as_trouser':(y==3)&(pred==1),
 'edge_rescued':(pred!=y)&(edgepred==y),
 'edge_regressed':(pred==y)&(edgepred!=y),
}
report={}
for name,mask in masks.items():
    report[name]={'count':int(mask.sum()),'edge_center':edge['b'][mask,4,2:5,2].mean(1).tolist(),'gap_center':out['b'][mask,4,2:5,2].mean(1).tolist(),'mean_gap_map':out['b'][mask,4].mean(0).tolist()}
write('diagnostics/i07-gap-causal.json',report)
print('GAP_GROUPS',json.dumps({k:{'count':v['count'],'edge_center_mean':sum(v['edge_center'])/max(1,v['count']),'gap_center_mean':sum(v['gap_center'])/max(1,v['count'])} for k,v in report.items()}))
fig,ax=plt.subplots(6,12,figsize=(18,10))
for row,(name,mask) in enumerate(masks.items()):
    ids=torch.where(mask)[0][:4]
    for col,i in enumerate(ids):
        ax[row,3*col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1)
        ax[row,3*col].set_title(f'{int(i)} {LABELS[int(y[i])]}',fontsize=7)
        ax[row,3*col+1].imshow(edge['b'][i,4],cmap='magma',vmin=0,vmax=.6)
        ax[row,3*col+2].imshow(out['b'][i,4],cmap='magma',vmin=0,vmax=.3)
    ax[row,0].set_ylabel(name)
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i07-trouser-gap-errors.png',dpi=120);plt.close(fig)
it.finish(it.base,'Rejected edge-density trouser readout in iteration 6. A disconnected valley detector and paired rescue/regression images now test whether the apparent inner-leg cue actually distinguishes hard trouser/dress cases.')
write('research-state.json',{'iteration':7,'incumbent':'iter-07.pt','next':'Inspect gap contrast in true errors; reject the feature if it only separates already-correct examples. Then investigate early brightness-channel redundancy.'})
