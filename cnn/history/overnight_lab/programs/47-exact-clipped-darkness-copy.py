from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(47,__file__)
def clipped_dark_copy(s):
    assert torch.count_nonzero(s['conv2.weight'][:,2])==0
    # maxpool(ReLU(u+b))-maxpool(ReLU(u)) = min(maxpool(ReLU(u+b)),b)
    # for b>=0, since both monotone functions share a maximizing spatial input.
    s['conv1.weight'][2]=s['conv1.weight'][4].clone();s['conv1.bias'][2]=0.
    dc=s['conv1.weight'][3].sum();db=s['conv1.bias'][4]
    w=s['conv1.weight'][6,0];edge_dc=w.sum();gain=(w[:,2].sum()-w[:,0].sum())/2
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,4,1,1]=1/db;s['conv2.weight'][4,2,1,1]=-1/db
    s['conv2.weight'][4,3,0,1]=.5/dc;s['conv2.weight'][4,3,2,1]=-1/dc
    s['conv2.weight'][4,6,1,2]=.5/gain
    s['conv2.weight'][4,3,1,2]=-.5*edge_dc/(gain*dc)
    total_brightness=.5-1-.5*edge_dc/gain
    s['conv2.bias'][4]=-1.5-total_brightness*s['conv1.bias'][3]/dc-.5*s['conv1.bias'][6]/gain
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-clipped-dark-copy',clipped_dark_copy,base='i37-mean-centered-brightness-consolidation.pt',reason='Iteration46 shows the original channel4 overshoots carry useful information and must remain in existing paths. Use the freed first-layer channel2 to duplicate channel4 with zero bias, creating an exact clipped copy as A4-A2 after max pooling. Existing consumers still receive original A4. The new cavity circuit alone consumes the bounded copy plus the fixed above/right/below cues. This is a monotonicity identity, not a fitted approximation; consolidation/pocket cost remains.')
out=it.probe(p,tag='clipped-copy-practice',split='all',keep=True)
ref=cached('i36-pocket-top-practice');db=state(p)['conv1.bias'][4]
print('CLIP_IDENTITY_MAX_ERROR',float(((out['a'][:,4]-out['a'][:,2])-ref['a'][:,4].clamp(max=db)).abs().max()))
control=cached('i37-centered-consolidation-practice');print('UNCHANGED_NON_TOP_LOGITS',float((out['z'][:,1:]-control['z'][:,1:]).abs().max()))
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
syn=it.probe(p,tag='clipped-copy-synthetic',ids=torch.arange(11),transform=lambda _:x.cuda(),keep=True)
r={'synthetic':{name:{'map':syn['b'][i,4].tolist(),'peak':float(syn['b'][i,4].max()),'heel_cells':syn['b'][i,4,3:,3:].tolist()} for i,name in enumerate(names)},'groups':{}}
y=out['y'];pred=ref['z'].argmax(1);level=out['b'][:,4,3:,3:].sum((1,2))
for true,predicted in [(5,5),(5,7),(5,9),(7,7),(7,9),(9,9),(9,7)]:
    mask=(y==true)&(pred==predicted);v=level[mask];r['groups'][f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'mean':float(v.mean()),'active_fraction':float((v>0).float().mean())}
write('diagnostics/i47-clipped-copy.json',r);print('CLIPPED_COPY',json.dumps(r))
it.finish(it.base,'Exact bounded copy identity tested without replacing the original useful edge channel. New cavity feature remains disconnected; branch pays the same measured consolidation and removed-pocket costs. No classifier selection.')
r=read('research-state.json');r.update(iteration=47,next_iteration=48,incumbent='iter-47.pt',incumbent_hash=sha('iter-47.pt'),updated_unix=time.time(),next='Inspect exact clipped-copy identity and cavity selectivity. Existing A4 path was preserved; new first-layer2 invalidates initial A caches in this branch. Do not confuse an exact primitive identity with proof of useful classification.');write('research-state.json',r)
