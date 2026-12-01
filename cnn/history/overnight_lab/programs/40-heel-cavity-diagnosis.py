from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(40,__file__)
def heel_cavity(s):
    dc=s['conv1.weight'][3].sum();dark_bias=s['conv1.bias'][4]
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,4,2,1]=1/dark_bias
    s['conv2.weight'][4,3,0,1]=.5/dc
    s['conv2.weight'][4,3,2,2]=.5/dc
    s['conv2.bias'][4]=-1.5-s['conv1.bias'][3]/dc
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-heel-cavity',heel_cavity,reason='Inspect an explicit conjunction of dark lower-center (normalized existing negative-DC conv1 channel4), brightness above, and brightness to the right. Ideal binary conjunction: dark+0.5above+0.5right-1.5; zero on uniform regions and on a single bright neighbor. Existing channels5/8 already react to heel cuts but hard footwear groups overlap in their natural contributions. This alternate use of conv2 channel4 is disconnected; it temporarily removes the selected tiny top-pocket readout and is not selected.')
out=it.probe(p,tag='heel-cavity-practice',split='all',keep=True)
ref=cached('i36-pocket-top-practice');print('FOOTWEAR_LOGIT_MAX_CHANGE',float((out['z'][:,[5,7,9]]-ref['z'][:,[5,7,9]]).abs().max()))
x=torch.zeros(8,1,28,28)
x[0,:,12:24,3:27]=.8
x[1]=x[0];x[1,:,19:24,16:23]=0
x[2]=x[0];x[2,:,19:24,16:27]=0
x[3]=x[0];x[3,:,12:24,16:23]=0
x[4]=x[0];x[4,:,17:24,13:23]=0
x[5]=x[0];x[5,:,19:24,16:23]=.4
x[6]=.8;x[7]=0
names=['flat_sole','heel_cavity','no_right_heel','vertical_gap','wide_deep_cavity','shallow_dark_cavity','uniform_bright','uniform_dark']
syn=it.probe(p,tag='heel-cavity-synthetic',ids=torch.arange(8),transform=lambda _:x.cuda(),keep=True)
report={'synthetic':{name:{'map':syn['b'][i,4].tolist(),'peak':float(syn['b'][i,4].max()),'heel_cells':syn['b'][i,4,3:,3:].tolist()} for i,name in enumerate(names)},'groups':{}}
y=out['y'];pred=ref['z'].argmax(1);level=out['b'][:,4,3:,3:].sum((1,2))
for true,predicted in [(5,5),(5,7),(5,9),(7,7),(7,9),(9,9),(9,7)]:
    mask=(y==true)&(pred==predicted);v=level[mask];report['groups'][f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'mean':float(v.mean()),'active_fraction':float((v>0).float().mean()),'mean_map':out['b'][mask,4].mean(0).tolist()}
write('diagnostics/i40-heel-cavity.json',report);print('HEEL_CAVITY',json.dumps(report))
fig,axes=plt.subplots(3,8,figsize=(12,5))
for row,c in enumerate([5,7,9]):
    ix=torch.where(y==c)[0];ix=ix[torch.argsort(level[ix],descending=True)[:8]]
    for col,i in enumerate(ix):
        axes[row,col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1);axes[row,col].set_title(f'{int(i)} {LABELS[int(pred[i])]}\n{float(level[i]):.2f}',fontsize=7);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
    axes[row,0].set_ylabel(LABELS[c])
fig.tight_layout();fig.savefig('diagnostics/i40-heel-cavity-high.png',dpi=130);plt.close(fig)
it.finish(it.base,'Disconnected three-cue heel-cavity circuit. Natural footwear logits exactly match the incumbent; top-pocket output was removed only in this unselected diagnostic candidate. Synthetic truth-table controls and high natural responders determine whether the proposed feature exists before any readout.')
r=read('research-state.json');r.update(iteration=40,next_iteration=41,incumbent='iter-40.pt',incumbent_hash=sha('iter-40.pt'),updated_unix=time.time(),next='Inspect synthetic heel-cavity selectivity and natural high responders. The existing conv1 negative-DC channel is also edge-sensitive, so the ideal conjunction may fail. Do not add a readout unless the circuit actually isolates relevant morphology.');write('research-state.json',r)
