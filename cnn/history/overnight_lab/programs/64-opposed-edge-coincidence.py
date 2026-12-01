from lab import *
it=Iteration(64,__file__)
def opposed_edge_coincidence(s):
    w=s['conv1.weight'][:,0];dc=w.sum((1,2));g1=(w[1,:,0].sum()-w[1,:,2].sum())/2;g6=(w[6,:,2].sum()-w[6,:,0].sum())/2
    assert g1>0 and g6>0
    s['conv2.weight'][4].zero_()
    # Falling edge in one pooled column, rising edge in its right neighbor.
    # Normalize unit-step gains, cancel each source DC, average vertically.
    s['conv2.weight'][4,1,:,1]=1/(3*g1)
    s['conv2.weight'][4,6,:,2]=1/(3*g6)
    s['conv2.weight'][4,3,:,1]=-dc[1]/(3*g1*dc[3])
    s['conv2.weight'][4,3,:,2]=-dc[6]/(3*g6*dc[3])
    s['conv2.bias'][4]=-s['conv1.bias'][1]/g1-s['conv1.bias'][6]/g6+(dc[1]/g1+dc[6]/g6)*s['conv1.bias'][3]/dc[3]-1.
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-opposed-edge-coincidence',opposed_edge_coincidence,reason='Earlier edge-density5 averaged unnormalized opposing responses over3x3 and used a low threshold; it did not require their spatial coincidence. Use falling edge1 at one pooled column and rising edge6 at its adjacent right column, normalized by exact kernel unit-step gains, with separate DC corrections and vertical3-row averaging. Threshold the summed normalized evidence at1, the response of one ideal unit edge, to require both sides of a narrow dark gap. No first-layer capacity change, threshold/location sweep or fitting. Channel4 replaces pocket but remains disconnected for synthetic and natural diagnosis.')
out=it.probe(p,tag='opposed-coincidence-practice',split='all',cache='i59-centered-parity-practice',keep=True)
x=torch.zeros(14,1,28,28);x[1]=.8;x[2,:,:,:14]=.8;x[3,:,:,14:]=.8
for i,start,stop in [(4,14,15),(5,13,15),(6,13,16),(7,12,17)]:x[i]=.8;x[i,:,:,start:stop]=0
x[8,:,:,14]=.8;x[9]=.8;x[9,:,14,:]=0;x[10,:,:,::2]=.8;x[11,:,::2,:]=.8
x[12,:,4:26,7:13]=.8;x[12,:,4:26,15:21]=.8;x[13,:,4:26,7:21]=.8
names=['uniform_dark','uniform_bright','single_falling_edge','single_rising_edge','dark_gap_1px','dark_gap_2px','dark_gap_3px','dark_gap_5px','bright_line_1px','horizontal_dark_line','vertical_stripes','horizontal_stripes','two_legs_gap','filled_two_legs']
syn=it.probe(p,tag='opposed-coincidence-synthetic',ids=torch.arange(14),transform=lambda _:x.cuda(),keep=True)
ref=cached('i59-centered-parity-practice');y=ref['y'];pred=ref['z'].argmax(1);f=out['b'][:,4]
report={'synthetic':{name:{'peak':float(syn['b'][i,4].max()),'center_column':syn['b'][i,4,:,2].tolist(),'map':syn['b'][i,4].tolist()} for i,name in enumerate(names)},'natural':{}}
for true,predicted in [(1,1),(1,3),(3,3),(3,1),(4,4),(4,2),(2,2),(2,4),(6,6),(6,2),(6,0)]:
    mask=(y==true)&(pred==predicted);v=f[mask,2:5,2].mean(1);center=f[mask,1:4,2].mean(1)
    report['natural'][f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'lower_center_mean':float(v.mean()) if mask.any() else None,'middle_center_mean':float(center.mean()) if mask.any() else None,'lower_center_quantiles':v.quantile(torch.tensor([.25,.5,.75])).tolist() if mask.any() else [],'side_mean':float(f[mask,1:4][:,:,[1,3]].mean()) if mask.any() else None}
print('UNCHANGED_NON_TOP_LOGIT_MAX',float((out['z'][:,1:]-ref['z'][:,1:]).abs().max()))
write('diagnostics/i64-opposed-edge-coincidence.json',report);print('OPPOSED_EDGE_COINCIDENCE',json.dumps(report))
it.finish(it.base,'Disconnected spatial coincidence of normalized opposing edges. Synthetic single-edge/narrow-gap/stripe controls and natural hard groups measured before any readout. No first-layer capacity cost, no selection or threshold sweep.')
r=read('research-state.json');r.update(iteration=64,next_iteration=65,incumbent='iter-64.pt',incumbent_hash=sha('iter-64.pt'),updated_unix=time.time(),next='Inspect64 opposing-edge coincidence. Does unit-normalized adjacent pairing detect1-2pixel valleys while rejecting single edges and horizontal lines? Check hard trousers/dresses and clothing plackets before any readout. Pocket replacement cost remains; selected59 unchanged. New64 feature uses first1/3/6 but full probes correctly used current59 A cache.');write('research-state.json',r)
