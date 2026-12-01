from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(41,__file__)
def open_heel_cavity(s):
    dc=s['conv1.weight'][3].sum();dark_bias=s['conv1.bias'][4]
    # On a dark-to-bright horizontal step, the positive bottom kernel row is
    # the source of channel4's excess over its black-field baseline.
    q=s['conv1.weight'][4,0,2].sum()/dark_bias
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,4,1,1]=1/dark_bias
    s['conv2.weight'][4,3,0,1]=.5/dc
    s['conv2.weight'][4,3,1,2]=.5/dc
    s['conv2.weight'][4,3,2,1]=-q/dc
    s['conv2.bias'][4]=-1.5-(1-q)*s['conv1.bias'][3]/dc
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-open-heel-cavity',open_heel_cavity,reason='Iteration40 misidentified upward bright sole edges as darkness because conv1 channel4 has a positive bottom row. Subtract its exact positive-row DC gain times brightness immediately below, and move the conjunction center one first-layer cell upward so this below measurement fits the 3x3 kernel. Preserve the same ideal conjunction threshold1.5. This also requires an open dark region below a heel cavity, rejecting dark stripes above a bright sole. No readout and no coefficient sweep.')
out=it.probe(p,tag='open-cavity-practice',split='all',keep=True)
ref=cached('i36-pocket-top-practice');print('FOOTWEAR_LOGIT_MAX_CHANGE',float((out['z'][:,[5,7,9]]-ref['z'][:,[5,7,9]]).abs().max()))
x=torch.zeros(9,1,28,28)
x[0,:,12:24,3:27]=.8
x[1]=x[0];x[1,:,19:24,16:23]=0
x[2]=x[0];x[2,:,19:24,16:27]=0
x[3]=x[0];x[3,:,12:24,16:23]=0
x[4]=x[0];x[4,:,17:24,13:23]=0
x[5]=x[0];x[5,:,19:24,16:23]=.4
x[6]=.8;x[7]=0
x[8]=x[0];x[8,:,17:21,16:23]=0
names=['flat_sole','heel_cavity','no_right_heel','vertical_gap','wide_deep_cavity','shallow_dark_cavity','uniform_bright','uniform_dark','closed_stripe']
syn=it.probe(p,tag='open-cavity-synthetic',ids=torch.arange(9),transform=lambda _:x.cuda(),keep=True)
report={'synthetic':{name:{'map':syn['b'][i,4].tolist(),'peak':float(syn['b'][i,4].max()),'heel_cells':syn['b'][i,4,3:,3:].tolist()} for i,name in enumerate(names)},'groups':{}}
y=out['y'];pred=ref['z'].argmax(1);level=out['b'][:,4,3:,3:].sum((1,2))
for true,predicted in [(5,5),(5,7),(5,9),(7,7),(7,9),(9,9),(9,7)]:
    mask=(y==true)&(pred==predicted);v=level[mask];report['groups'][f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'mean':float(v.mean()),'active_fraction':float((v>0).float().mean()),'mean_map':out['b'][mask,4].mean(0).tolist()}
write('diagnostics/i41-open-cavity.json',report);print('OPEN_CAVITY',json.dumps(report))
fig,axes=plt.subplots(3,8,figsize=(12,5))
for row,c in enumerate([5,7,9]):
    ix=torch.where(y==c)[0];ix=ix[torch.argsort(level[ix],descending=True)[:8]]
    for col,i in enumerate(ix):
        axes[row,col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1);axes[row,col].set_title(f'{int(i)} {LABELS[int(pred[i])]}\n{float(level[i]):.3f}',fontsize=7);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
    axes[row,0].set_ylabel(LABELS[c])
fig.tight_layout();fig.savefig('diagnostics/i41-open-cavity-high.png',dpi=130);plt.close(fig)
it.finish(it.base,'Disconnected open-below heel-cavity circuit, with algebraically derived inhibition of the known upward-edge confound. Synthetic controls include a closed stripe. No classifier readout or selection.')
r=read('research-state.json');r.update(iteration=41,next_iteration=42,incumbent='iter-41.pt',incumbent_hash=sha('iter-41.pt'),updated_unix=time.time(),next='Inspect whether edge compensation removed flat soles/closed stripes while preserving real open heel cavities. Use synthetic and natural evidence before any boot readout; no strength sweep.');write('research-state.json',r)
