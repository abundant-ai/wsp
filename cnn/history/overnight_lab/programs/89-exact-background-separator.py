from lab import *
it=Iteration(89,__file__)
def exact_background_separator(s):
    s['conv1.weight'][2].zero_();s['conv1.weight'][2,0,1,1]=-255.;s['conv1.bias'][2]=1.
    s['conv2.weight'][:,2].zero_();s['conv2.weight'][4].zero_()
    s['conv2.weight'][4,2,:,1]=2/3;s['conv2.weight'][4,2,:,0]=-1/3;s['conv2.weight'][4,2,:,2]=-1/3;s['conv2.bias'][4]=-1.
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-exact-background-separator',exact_background_separator,reason='Diagnostic-only, ineligible for selection. Existing intensity/edge gaps and nativeB11 miss visible narrow splits in87c/d/88a. For verified8-bit editor intensities, ReLU(1-255*x) at the central input pixel is an exactzero-background indicator, without a fitted threshold. First maxpool preserves any zero in each2x2 cell instead of filling narrow black gaps with brighter pixels. C2 averages vertically and computes2*center-left-right-1, requiring a sustained background column bracketed by nonbackground columns; single edges/isolated dots/printed nonzero dark lines are controls. Width/pooling-phase limits are explicit. Clear old input2 routes and disconnectchannel4 solely to inspect this feature; this does not solve capacity. Any realization must restore other computations through an explicitly tested consolidation and pay both selected pocket readout losses. No threshold/width/gain/location sweep.')
x=torch.zeros(12,1,28,28);x[1]=.8;x[2,:,:,:14]=.8;x[3,:,:,14:]=.8
for i,start,end in [(4,14,15),(5,13,15),(6,13,16),(7,12,17)]:x[i]=.8;x[i,:,:,start:end]=0
x[8]=1/255;x[8,:,:,14]=0;x[9]=.8;x[9,:,:,14]=1/255;x[10]=.8;x[10,:,14,14]=0;x[11,:,:,14]=.8
names=['black','uniform_bright','falling_edge','rising_edge','zero_gap1','zero_gap2','zero_gap3','zero_gap5','zero_gap_on_one_level_foreground','nonzero_dark_line','isolated_zero_pixel','bright_line_on_black']
syn=it.probe(p,tag='background-separator-controls',ids=torch.arange(12),transform=lambda _:x.cuda(),keep=True)
report={'scope':'Exactzero indicator from fixed one-quantization-step threshold and a bounded Boolean-style narrow-gap circuit. Synthetic labels/accuracy ignored. Candidate is disconnected and never selected; old firstchannel2 routes and both pocket readouts are absent, so diagnostic classifier accuracy is not feature benefit. No capacity claim.','synthetic':{name:{'feature_peak':float(syn['b'][i,4].max()),'center_column':syn['b'][i,4,:,2].tolist()} for i,name in enumerate(names)},'datasets':{}}
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');quant_error=float((it.data['x']*255-(it.data['x']*255).round()).abs().max());assert quant_error<2e-5
    out=it.probe(p,tag='background-separator-'+name,ids=torch.arange(n),keep=True);a2=out['a'][:,2];binary_error=float(torch.minimum(a2.abs(),(a2-1).abs()).max());assert binary_error<1e-5
    ref=cached('i84-centered-forefoot-'+name);y=ref['y'];pred=ref['z'].argmax(1);f=out['b'][:,4];leg=f[:,2:5,2].mean(1);strap=f[:,1:5][:,:,[0,4]].mean((1,2));forefoot=f[:,2:4,1:3].mean((1,2));groups={}
    for label,m,v in [('trouser_as_dress',(y==1)&(pred==3),leg),('dress_as_trouser',(y==3)&(pred==1),leg),('correct_trouser',(y==1)&(pred==1),leg),('bag_as_shirt',(y==8)&(pred==6),strap),('shirt_as_bag',(y==6)&(pred==8),strap),('missed_sandal_as_sneaker',(y==5)&(pred==7),forefoot),('false_sandal_sneaker',(y==7)&(pred==5),forefoot)]:
        vv=v[m];groups[label]={'count':int(m.sum()),'cue_mean':float(vv.mean()) if len(vv) else None,'active_count':int((vv>0).sum()),'quartiles':vv.quantile(torch.tensor([.25,.5,.75,.9])).tolist() if len(vv) else [],'first8_ids':ref['ids'][m][:8].tolist(),'first8_values':vv[:8].tolist()}
    report['datasets'][name]={'input_quantization_max_error':quant_error,'indicator_binary_max_error':binary_error,'indicator_mean':float(a2.mean()),'groups':groups}
write('diagnostics/i89-background-separator-report.json',report);print('BACKGROUND_SEPARATOR',json.dumps(report))
it.finish(it.base,'New exact-background narrow separator inspected in synthetic and real inputs with first-layer capacity explicitly unpaid and head disconnected. No weight selection or threshold sweep; current84 remains.')
r=read('research-state.json');r.update(iteration=89,next_iteration=90,incumbent='iter-89.pt',incumbent_hash=sha('iter-89.pt'),updated_unix=time.time(),next='Inspect89 exact-background indicator/circuit and hardgroup availability before any readout or capacity realization. Candidate is disconnected and hasremoved oldA2routes and bothpocketreadouts; do not treat its scores as featurebenefit or selectit. Fixedquantization threshold255 isnot tunable; no width/gain/location sweep.88a nativeinnerleg contrast reinforceswrongtrouser/dress groups, so no nativeheadamplification. Current84 remainsselected; original currentA/Brefs84unchanged.')
write('research-state.json',r)
