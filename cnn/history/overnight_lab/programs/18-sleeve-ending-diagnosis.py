from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(18,__file__)
def ending_detector(s):
    dc=s['conv1.weight'][3].sum()
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,3,0].fill_(1/(3*float(dc)))
    s['conv2.weight'][4,3,2].fill_(-1/(3*float(dc)))
    s['conv2.bias'][4]=-.12
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-sleeve-ending',ending_detector,reason='Several shirt-as-coat images visibly have sleeves ending above the lower arms. Test a physical downward brightness edge in dead channel 4: normalized brightness above minus below, threshold 0.12. Upper outer feature positions can represent short sleeve endings. Keep readout disconnected until checking where this computation actually fires.')
out=it.probe(p,tag='sleeve-ending-practice',split='all',keep=True)
ref=cached('i17-footwear-offset-practice');y=out['y'];pred=ref['z'].argmax(1);f=out['b'][:,4]
print('DISCONNECTED_LOGIT_MAX',float((out['z']-ref['z']).abs().max()))
masks={'top_correct':(y==0)&(pred==0),'shirt_correct':(y==6)&(pred==6),'shirt_as_coat':(y==6)&(pred==4),'coat_correct':(y==4)&(pred==4),'coat_as_shirt':(y==4)&(pred==6),'pullover_correct':(y==2)&(pred==2)}
report={}
for name,mask in list(masks.items())+[(LABELS[c],y==c) for c in range(10)]:
    signal=f[mask,1:3][:,:,[0,4]].mean((1,2))
    report[name]={'count':int(mask.sum()),'upper_outer_mean':float(signal.mean()),'upper_outer_quartiles':signal.quantile(torch.tensor([.25,.5,.75])).tolist(),'lower_outer_mean':float(f[mask,3:5][:,:,[0,4]].mean()),'map':f[mask].mean(0).tolist()}
print('SLEEVE_FEATURE',json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='map'} for k,v in report.items()}));write('diagnostics/i18-sleeve-feature.json',report)
fig,ax=plt.subplots(6,12,figsize=(18,10))
for row,(name,mask) in enumerate(masks.items()):
    for col,i in enumerate(torch.where(mask)[0][:6]):
        ax[row,2*col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1);ax[row,2*col].set_title(f'id {int(i)}',fontsize=7)
        ax[row,2*col+1].imshow(f[i],cmap='magma',vmin=0,vmax=.4)
    ax[row,0].set_ylabel(name)
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i18-sleeve-examples.png',dpi=120);plt.close(fig)
it.finish(it.base,'Disconnected downward-edge feature inspected as a possible short-sleeve cue. No new behavioral edit. Current incumbent contains five manually specified head offsets; convolutional weights remain at the initial checkpoint.')
write('research-state.json',{'iteration':18,'incumbent':'iter-18.pt','next':'Inspect sleeve-ending maps and hard-case distributions before deciding whether any readout is justified. Continue adaptive research through the fixed editing deadline.'})
