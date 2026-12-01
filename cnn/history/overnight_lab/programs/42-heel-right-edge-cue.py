from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(42,__file__)
def right_edge_cavity(s):
    dc=s['conv1.weight'][3].sum();db=s['conv1.bias'][4]
    q=s['conv1.weight'][4,0,2].sum()/db
    w=s['conv1.weight'][6,0];edge_dc=w.sum();gain=(w[:,2].sum()-w[:,0].sum())/2
    assert gain>0
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,4,1,1]=1/db
    s['conv2.weight'][4,3,0,1]=.5/dc
    s['conv2.weight'][4,3,2,1]=-q/dc
    s['conv2.weight'][4,6,1,2]=.5/gain
    s['conv2.weight'][4,3,1,2]=-.5*edge_dc/(gain*dc)
    total_brightness=.5-q-.5*edge_dc/gain
    s['conv2.bias'][4]=-1.5-total_brightness*s['conv1.bias'][3]/dc-.5*s['conv1.bias'][6]/gain
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-edge-cavity',right_edge_cavity,reason='Input maps show normalized brightness blurs thin heels while first-layer right-edge channel6 remains responsive. Replace the right-brightness half-cue by DC/bias-corrected right-edge response, normalized by its signed horizontal step gain. Preserve the prior dark/above/below conjunction and threshold1.5. This is an algebraic cue substitution, not fitted gain search. Require synthetic thin-heel and closed-stripe controls before any readout.')
out=it.probe(p,tag='edge-cavity-practice',split='all',keep=True)
ref=cached('i36-pocket-top-practice');print('FOOTWEAR_LOGIT_MAX_CHANGE',float((out['z'][:,[5,7,9]]-ref['z'][:,[5,7,9]]).abs().max()))
x=torch.zeros(11,1,28,28);x[0,:,12:24,3:27]=.8
x[1]=x[0];x[1,:,19:24,16:23]=0
x[2]=x[0];x[2,:,19:24,16:27]=0
x[3]=x[0];x[3,:,12:24,16:23]=0
x[4]=x[0];x[4,:,17:24,13:23]=0
x[5]=x[0];x[5,:,19:24,16:23]=.4
x[6]=.8;x[7]=0
x[8]=x[0];x[8,:,17:21,16:23]=0
x[9]=x[0];x[9,:,19:24,16:25]=0
x[10]=x[0];x[10,:,19:24,16:26]=0
names=['flat_sole','heel_cavity','no_right_heel','vertical_gap','wide_deep_cavity','shallow_dark_cavity','uniform_bright','uniform_dark','closed_stripe','two_pixel_heel','one_pixel_heel']
syn=it.probe(p,tag='edge-cavity-synthetic',ids=torch.arange(11),transform=lambda _:x.cuda(),keep=True)
r={'synthetic':{name:{'map':syn['b'][i,4].tolist(),'peak':float(syn['b'][i,4].max()),'heel_cells':syn['b'][i,4,3:,3:].tolist()} for i,name in enumerate(names)},'groups':{}}
y=out['y'];pred=ref['z'].argmax(1);level=out['b'][:,4,3:,3:].sum((1,2))
for true,predicted in [(5,5),(5,7),(5,9),(7,7),(7,9),(9,9),(9,7)]:
    mask=(y==true)&(pred==predicted);v=level[mask];r['groups'][f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'mean':float(v.mean()),'active_fraction':float((v>0).float().mean()),'mean_map':out['b'][mask,4].mean(0).tolist()}
write('diagnostics/i42-edge-cavity.json',r);print('EDGE_CAVITY',json.dumps(r))
fig,axes=plt.subplots(3,8,figsize=(12,5))
for row,c in enumerate([5,7,9]):
    ix=torch.where(y==c)[0];ix=ix[torch.argsort(level[ix],descending=True)[:8]]
    for col,i in enumerate(ix):
        axes[row,col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1);axes[row,col].set_title(f'{int(i)} {LABELS[int(pred[i])]}\n{float(level[i]):.3f}',fontsize=7);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
    axes[row,0].set_ylabel(LABELS[c])
fig.tight_layout();fig.savefig('diagnostics/i42-edge-cavity-high.png',dpi=130);plt.close(fig)
it.finish(it.base,'Disconnected right-edge substitution in heel-cavity circuit. Synthetic thin heels and closed stripes expose whether the proposed cue substitution improves morphology selectivity. No readout or selection.')
r=read('research-state.json');r.update(iteration=42,next_iteration=43,incumbent='iter-42.pt',incumbent_hash=sha('iter-42.pt'),updated_unix=time.time(),next='Inspect right-edge cavity controls. If the open-cavity mechanism still fails to reject closed stripes, preserve negative evidence and reconsider the representation rather than adding a class readout or sweeping gains.');write('research-state.json',r)
