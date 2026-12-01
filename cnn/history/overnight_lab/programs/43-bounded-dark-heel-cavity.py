from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(43,__file__)
def bounded_dark_cavity(s):
    # Base37 has all conv2 uses of first-layer channel2 consolidated into3.
    assert torch.count_nonzero(s['conv2.weight'][:,2])==0
    s['conv1.weight'][2].fill_(-1/9);s['conv1.bias'][2]=1.
    dc=s['conv1.weight'][3].sum();w=s['conv1.weight'][6,0]
    edge_dc=w.sum();gain=(w[:,2].sum()-w[:,0].sum())/2
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,2,1,1]=1.
    s['conv2.weight'][4,3,0,1]=.5/dc
    s['conv2.weight'][4,3,2,1]=-1/dc
    s['conv2.weight'][4,6,1,2]=.5/gain
    s['conv2.weight'][4,3,1,2]=-.5*edge_dc/(gain*dc)
    total_brightness=.5-1-.5*edge_dc/gain
    s['conv2.bias'][4]=-1.5-total_brightness*s['conv1.bias'][3]/dc-.5*s['conv1.bias'][6]/gain
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-bounded-dark-cavity',bounded_dark_cavity,base='i37-mean-centered-brightness-consolidation.pt',reason='The existing darkness proxy also detects upward edges and still admits closed-stripe confounds after compensation. In the previously measured unselected consolidation branch, replace freed first-layer channel2 by exact bounded darkness ReLU(1-mean3x3(image)); max pooling now preserves local darkness rather than bright extrema. Combine center darkness, half brightness above, half normalized right-edge evidence, and negative brightness below, threshold1.5. This representation change must pay the consolidation cost and replaces the tiny selected pocket feature; no readout or acceptance yet.')
out=it.probe(p,tag='bounded-cavity-practice',split='all',keep=True)
control=cached('i37-centered-consolidation-practice');print('UNCHANGED_NON_TOP_LOGITS',float((out['z'][:,1:]-control['z'][:,1:]).abs().max()))
ref=cached('i36-pocket-top-practice')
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
syn=it.probe(p,tag='bounded-cavity-synthetic',ids=torch.arange(11),transform=lambda _:x.cuda(),keep=True)
r={'synthetic':{name:{'map':syn['b'][i,4].tolist(),'peak':float(syn['b'][i,4].max()),'heel_cells':syn['b'][i,4,3:,3:].tolist()} for i,name in enumerate(names)},'groups':{}}
y=out['y'];pred=ref['z'].argmax(1);level=out['b'][:,4,3:,3:].sum((1,2))
for true,predicted in [(5,5),(5,7),(5,9),(7,7),(7,9),(9,9),(9,7)]:
    mask=(y==true)&(pred==predicted);v=level[mask];r['groups'][f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'mean':float(v.mean()),'active_fraction':float((v>0).float().mean()),'mean_map':out['b'][mask,4].mean(0).tolist()}
write('diagnostics/i43-bounded-cavity.json',r);print('BOUNDED_CAVITY',json.dumps(r))
fig,axes=plt.subplots(3,8,figsize=(12,5))
for row,c in enumerate([5,7,9]):
    ix=torch.where(y==c)[0];ix=ix[torch.argsort(level[ix],descending=True)[:8]]
    for col,i in enumerate(ix):
        axes[row,col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1);axes[row,col].set_title(f'{int(i)} {LABELS[int(pred[i])]}\n{float(level[i]):.3f}',fontsize=7);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
    axes[row,0].set_ylabel(LABELS[c])
fig.tight_layout();fig.savefig('diagnostics/i43-bounded-cavity-high.png',dpi=130);plt.close(fig)
it.finish(it.base,'Disconnected cavity circuit with a new bounded first-layer darkness representation. The consolidation-only branch is the control; its natural classification loss is not waived. No readout or selection.')
r=read('research-state.json');r.update(iteration=43,next_iteration=44,incumbent='iter-43.pt',incumbent_hash=sha('iter-43.pt'),updated_unix=time.time(),next='Inspect bounded-darkness cavity controls and natural examples. New conv1 channel2 invalidates initial A caches for this branch. If selectivity succeeds, separately measure the branch cost and a single justified readout; if it remains weak, preserve the representation failure.');write('research-state.json',r)
