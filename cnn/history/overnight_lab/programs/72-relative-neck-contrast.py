from lab import *
it=Iteration(72,__file__)
def relative_pocket(s):
    dc=s['conv1.weight'][3].sum();bias=s['conv1.bias'][3]
    # Surrounding brightness S is the mean of upper-left, upper-right and lower
    # center. Original detector is ReLU(S-C-.1); this tests ReLU(.9*S-C).
    k=torch.tensor([[.3,-1.,.3],[0.,0.,0.],[0.,.3,0.]])
    s['conv2.weight'][4].zero_();s['conv2.weight'][4,3]=k/dc
    s['conv2.bias'][4]=.1*bias/dc
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-relative-neck-contrast',relative_pocket,reason='The selected pocket36 uses absolute normalized brightness contrast0.1, which can suppress dark openings. Test the physically distinct relative criterion C<0.9*S, reusing the original0.1 as a10percent surround contrast fraction; no threshold search. S is the same three-cell support mean, C the same upper-center brightness. Correct the known first-layer3 bias algebraically, except unavoidable source ReLU clipping. Channel4 replaces current pocket but remains disconnected for causal and natural diagnosis, with no candidate selection.')
ref=cached('i59-centered-parity-practice');out=it.probe(p,tag='relative-neck-practice',split='all',cache='i59-centered-parity-practice',keep=True)
x=torch.zeros(10,1,28,28)
for i,level in [(0,.8),(1,.2),(2,.8),(3,.2),(4,.8),(5,.2),(6,.8),(7,.2)]:x[i,:,4:26,4:24]=level
# Deep narrow notch, same notch at one-quarter brightness; then shallow notches
# with the same relative depth. Filled bodies and vertical slits are controls.
x[0,:,4:10,12:16]=0;x[1,:,4:10,12:16]=0
x[2,:,4:10,12:16]=.64;x[3,:,4:10,12:16]=.16
x[6,:,4:26,12:16]=0;x[7,:,4:26,12:16]=0
x[8]=.8;x[9]=.2
names=['bright_deep_notch','dark_deep_notch','bright_shallow_notch','dark_shallow_notch','bright_filled_body','dark_filled_body','bright_vertical_slit','dark_vertical_slit','bright_uniform','dark_uniform']
syn_old=it.probe(it.base,tag='absolute-neck-synthetic',ids=torch.arange(10),transform=lambda _:x.cuda(),keep=True)
syn_new=it.probe(p,tag='relative-neck-synthetic',ids=torch.arange(10),transform=lambda _:x.cuda(),keep=True)
report={'synthetic':{},'natural':{},'scope':'Fixed relative contrast formula, disconnected. Existing current59 predictions define natural groups. No changed classifier/readout scores are used for selection; synthetic labels are placeholders.'}
for i,name in enumerate(names):report['synthetic'][name]={'old_target':float(syn_old['b'][i,4,1,2]),'new_target':float(syn_new['b'][i,4,1,2]),'old_map':syn_old['b'][i,4].tolist(),'new_map':syn_new['b'][i,4].tolist()}
y=ref['y'];pred=ref['z'].argmax(1);old=ref['b'][:,4,1,2];new=out['b'][:,4,1,2]
for true,called in [(0,0),(0,3),(0,6),(3,0),(6,0),(2,0),(4,0),(3,3),(6,6)]:
    mask=(y==true)&(pred==called);n=int(mask.sum())
    report['natural'][f'{LABELS[true]}_as_{LABELS[called]}']={'count':n,'old_mean':float(old[mask].mean()) if n else None,'new_mean':float(new[mask].mean()) if n else None,'newly_active':int((mask&(old==0)&(new>0)).sum()),'new_quartiles':new[mask].quantile(torch.tensor([.25,.5,.75])).tolist() if n else []}
write('diagnostics/i72-relative-neck-contrast.json',report);print('RELATIVE_NECK',json.dumps({'synthetic':{k:{a:b for a,b in v.items() if not a.endswith('_map')} for k,v in report['synthetic'].items()},'natural':report['natural']}))
it.finish(it.base,'Disconnected relative neck-contrast detector tested against fixed bright/dark notch, uniform, body and slit controls and natural hard groups. No readout or checkpoint selection.')
r=read('research-state.json');r.update(iteration=72,next_iteration=73,incumbent='iter-72.pt',incumbent_hash=sha('iter-72.pt'),updated_unix=time.time(),next='Inspect72 relative-neck synthetic selectivity and natural hard-group responses before any readout. Selected59 remains. If mechanism supports one readout, original head gain2 and exact original row1,col2 location are the pre-existing semantic choice; no gain/threshold/location search. Audit/cache backup due through72.');write('research-state.json',r)
