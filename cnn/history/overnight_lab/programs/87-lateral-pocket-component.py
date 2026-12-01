from lab import *
it=Iteration(87,__file__)
def lateral_component(s):
    dc=s['conv1.weight'][3].sum();s['conv2.weight'][4].zero_();s['conv2.weight'][4,3,0]=torch.tensor([.5,-1.,.5])/dc
    s['conv2.bias'][4]=-.1;s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-lateral-pocket-component',lateral_component,reason='Diagnostic-only disconnected feature, ineligible for selection. Exact86 pool-winner decomposition found equal vertical contributions on84 rescuedsandals(.1260) and harmedothers(.1276), versus lateral.0653/.0417. Remove the below-center term and renormalize the remaining horizontal concavity to the same unit dark-center contrast gain: weights[.5,-1,.5] at the unchanged top-row anchor on normalized brightness3, same-.1threshold. This preservesDC and horizontalanchor while eliminating the verticalfirstmoment. Single-edge/stripe ambiguity is a known risk, explicitly tested. No component-strength, threshold, gain or location sweep. Disconnect both existing channel4 readouts for diagnosis; no checkpoint selection.')
x=torch.zeros(9,1,28,28);x[1]=.8;x[2,:,14:,:]=.8;x[3]=.8;x[3,:,:,13:16]=0
x[4,:,4:26,6:22]=.8;x[4,:,4:10,12:16]=0;x[5]=.8;x[5,:,12:16,12:16]=0;x[6]=.8;x[6,:,13:16,:]=0;x[7,:,:,13:16]=.8;x[8,:,:,14:]=.8
names=['black','uniform','bright_below_step','dark_vertical_slit','neck_notch','enclosed_dark_hole','dark_horizontal_stripe','bright_vertical_stripe','bright_right_step'];syn={}
for label,checkpoint in [('current',it.base),('lateral',p)]:
    out=it.probe(checkpoint,tag=label+'-lateral-controls',ids=torch.arange(9),transform=lambda _:x.cuda(),keep=True);syn[label]={name:{'peak':float(out['b'][i,4].max()),'forefoot_mean':float(out['b'][i,4,2:4,1:3].mean()),'map':out['b'][i,4].tolist()} for i,name in enumerate(names)}
report={'synthetic':syn,'datasets':{},'scope':'Disconnected lateral-only pocket feature with unchanged full-contrast gain and threshold; natural groups use current84 predictions. No changed classifier/readout selection.'}
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');tag='i84-centered-forefoot-'+name;ref=cached(tag);out=it.probe(p,tag='lateral-pocket-'+name,ids=torch.arange(n),cache=tag,keep=True)
    old=diag('i59-centered-parity-'+name);y=ref['y'];op=old['z'].argmax(1);np=ref['z'].argmax(1);rescued=(op!=y)&(np==y);regressed=(op==y)&(np!=y);v=out['b'][:,4,2:4,1:3].mean((1,2));neck=out['b'][:,4,1,2];groups={}
    masks={'84_rescued_sandal':rescued&(y==5),'84_regressed_other':regressed&(y!=5),'84_regressed_sandal':regressed&(y==5),'missed_sandal_as_sneaker':(y==5)&(np==7),'false_sandal_sneaker':(y==7)&(np==5),'missed_sandal_as_boot':(y==5)&(np==9),'false_sandal_boot':(y==9)&(np==5),'missed_top_as_shirt':(y==0)&(np==6),'false_top_shirt':(y==6)&(np==0)}
    for label,m in masks.items():groups[label]={'count':int(m.sum()),'forefoot_mean':float(v[m].mean()) if m.any() else None,'forefoot_active':int((v[m]>0).sum()),'neck_mean':float(neck[m].mean()) if m.any() else None,'forefoot_quartiles':v[m].quantile(torch.tensor([.25,.5,.75])).tolist() if m.any() else []}
    other=[1,2,3,4,6,7,8,9];err=float((out['z'][:,other]-ref['z'][:,other]).abs().max());assert err==0
    report['datasets'][name]={'unchanged_other_logits_max':err,'groups':groups}
write('diagnostics/i87-lateral-pocket-report.json',report);print('LATERAL_POCKET',json.dumps({'synthetic':{k:{n:{a:b for a,b in v.items() if a!='map'} for n,v in d.items()} for k,d in syn.items()},'datasets':report['datasets']}))
it.finish(it.base,'Disconnected lateral-only pocket component, with single-edge/stripe/neck/hole controls and natural hard-group evidence. No readout or candidate selection; current84 remains.')
r=read('research-state.json');r.update(iteration=87,next_iteration=88,incumbent='iter-87.pt',incumbent_hash=sha('iter-87.pt'),updated_unix=time.time(),next='Inspect87 lateral-only pocket single-edge/stripe controls and current84 hardgroups. Feature disconnected and ineligible. Only consider an unchanged-current-head plus predeclaredmean-restoration realization if evidence supports it; no coefficient, threshold or location sweep. Need preserve both currentneckline andforefoot functions, not only84shoe cohort. Current84 selected; references84 and59Acompatible.')
write('research-state.json',r)
