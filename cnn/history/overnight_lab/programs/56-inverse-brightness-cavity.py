from lab import *
it=Iteration(56,__file__)
def inverse_brightness_cavity(s):
    dc=s['conv1.weight'][3].sum();w=s['conv1.weight'][6,0];edge_dc=w.sum();gain=(w[:,2].sum()-w[:,0].sum())/2
    s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,3,1,1]=-1/dc
    s['conv2.weight'][4,3,0,1]=.5/dc
    s['conv2.weight'][4,3,2,1]=-1/dc
    s['conv2.weight'][4,6,1,2]=.5/gain
    s['conv2.weight'][4,3,1,2]=-.5*edge_dc/(gain*dc)
    total_brightness=-1+.5-1-.5*edge_dc/gain
    s['conv2.bias'][4]=-.5-total_brightness*s['conv1.bias'][3]/dc-.5*s['conv1.bias'][6]/gain
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-inverse-brightness-cavity',inverse_brightness_cavity,reason='The learned darkness4 has upward-edge overshoot; bounded-dark first-layer replacements incur measured capacity loss. Use absence of existing normalized max-pooled brightness3 as a conservative darkness cue: 1-Lcenter, then the previous +0.5Labove+0.5right-edge-Lbelow-1.5 conjunction. This is dark-minimum evidence over the pool, so true narrow holes may be suppressed; test causally before readout. No first-layer changes, threshold/gain sweep or fitted coefficients. Pocket feature4 is replaced and its small benefit must be repaid.')
out=it.probe(p,tag='inverse-cavity-practice',split='all',cache='i36-pocket-top-practice',keep=True)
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
syn=it.probe(p,tag='inverse-cavity-synthetic',ids=torch.arange(11),transform=lambda _:x.cuda(),keep=True)
it.use_data('development.pt');dev=it.probe(p,tag='inverse-cavity-development',ids=torch.arange(50000),cache='i02-development-baseline',keep=True)
report={'synthetic':{name:{'map':syn['b'][i,4].tolist(),'heel_cells':syn['b'][i,4,3:,3:].tolist()} for i,name in enumerate(names)},'datasets':{},'input_hashes':{n:sha('diagnostics/'+n+'.pt') for n in ['i36-pocket-top-practice','i36-pocket-top-development','i45-original-layer-cavity-control-development','i45-original-layer-heel-development']}}
for name,features,ref in [('practice',out,diag('i36-pocket-top-practice')),('development',dev,diag('i36-pocket-top-development'))]:
    y=features['y'];pred=ref['z'].argmax(1);v=features['b'][:,4,3:,3:].sum((1,2));masks={}
    for true,predicted in [(5,5),(5,7),(7,7),(7,9),(9,9),(9,7)]:masks[f'{LABELS[true]}_as_{LABELS[predicted]}']=(y==true)&(pred==predicted)
    if name=='development':
        old=diag('i45-original-layer-cavity-control-development')['z'].argmax(1);edited=diag('i45-original-layer-heel-development')['z'].argmax(1);masks.update(prior_readout_rescued=(old!=y)&(edited==y),prior_readout_regressed=(old==y)&(edited!=y))
    groups={}
    for label,mask in masks.items():
        groups[label]={'count':int(mask.sum()),'mean':float(v[mask].mean()) if mask.any() else None,'active':float((v[mask]>0).float().mean()) if mask.any() else None,'quartiles':v[mask].quantile(torch.tensor([.25,.5,.75])).tolist() if mask.any() else []}
    report['datasets'][name]=groups
    print(name.upper()+'_CONTROL_NON_TOP_ERROR',float((features['z'][:,1:]-ref['z'][:,1:]).abs().max()))
write('diagnostics/i56-inverse-brightness-cavity.json',report);print('INVERSE_CAVITY',json.dumps(report))
it.finish(it.base,'Disconnected cavity from low max-pooled brightness: synthetic controls and natural hard groups measured before any readout. First layer unchanged; pocket feature cost retained. No checkpoint selection.')
r=read('research-state.json');r.update(iteration=56,next_iteration=57,incumbent='iter-56.pt',incumbent_hash=sha('iter-56.pt'),updated_unix=time.time(),next='Inspect56 conservative inverse-brightness cavity. If synthetic selectivity and natural hard groups support it, test the same prespecified -2 sneaker lower-right readout used44/45 without gain/location changes. Otherwise preserve failure. Current first layer remains initial and selected36 is unchanged. Audits55/56 pending; compact mean_a support53/55 added locally.');write('research-state.json',r)
