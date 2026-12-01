from lab import *
it=Iteration(76,__file__)
x=torch.zeros(10,1,28,28)
for i,level in [(0,.8),(1,.2),(2,.8),(3,.2),(4,.8),(5,.2),(6,.8),(7,.2)]:x[i,:,4:26,4:24]=level
x[0,:,4:10,12:16]=0;x[1,:,4:10,12:16]=0;x[2,:,4:10,12:16]=.64;x[3,:,4:10,12:16]=.16;x[6,:,4:26,12:16]=0;x[7,:,4:26,12:16]=0;x[8]=.8;x[9]=.2
names=['bright_deep_notch','dark_deep_notch','bright_shallow_notch','dark_shallow_notch','bright_filled_body','dark_filled_body','bright_vertical_slit','dark_vertical_slit','bright_uniform','dark_uniform']
out=it.probe('i64-disconnected-opposed-edge-coincidence.pt',tag='gap-neck-synthetic',ids=torch.arange(10),transform=lambda _:x.cuda(),keep=True)
old=cached('i72-absolute-neck-synthetic');report={'scope':'Can a shared narrow dark-opening feature preserve current neck evidence while serving lower trouser gaps? Original gain/location choices would be unchanged; no classifier is scored here. This tests capacity sharing, not a threshold or location sweep.','synthetic':{},'datasets':{}}
for i,name in enumerate(names):report['synthetic'][name]={'current_neck':float(old['b'][i,4,1,2]),'gap_neck':float(out['b'][i,4,1,2]),'gap_lower_mean':float(out['b'][i,4,2:5,2].mean())}
for dataset,base_tag,gap_tag,off_tag in [('practice','i59-centered-parity-practice','i64-opposed-coincidence-practice','i61-pocket-ablation-practice'),('development','i59-centered-parity-development','i65-opposed-gap-readout-development','i61-pocket-ablation-development')]:
    base=cached(base_tag);gap=cached(gap_tag);off=diag(off_tag)
    assert torch.equal(base['ids'],gap['ids']) and torch.equal(base['ids'],off['ids'])
    s=state(base['checkpoint']);g=state(gap['checkpoint'])
    for key in ['conv1.weight','conv1.bias']:assert torch.equal(s[key],g[key])
    y=base['y'];pred=base['z'].argmax(1);oldpred=off['z'].argmax(1);neck=base['b'][:,4,1,2];newneck=gap['b'][:,4,1,2];groups={}
    masks={'pocket_rescued_tops':(y==0)&(pred==0)&(oldpred!=0),'pocket_regressed_other':(y!=0)&(oldpred==y)&(pred==0)}
    for true,called in [(0,0),(0,3),(0,6),(3,0),(6,0),(3,3),(6,6)]:masks[LABELS[true]+'_as_'+LABELS[called]]=(y==true)&(pred==called)
    for name,mask in masks.items():
        n=int(mask.sum());groups[name]={'count':n,'pocket_mean':float(neck[mask].mean()) if n else None,'gap_neck_mean':float(newneck[mask].mean()) if n else None,'gap_neck_nonzero':int((newneck[mask]>0).sum()),'gap_neck_quartiles':newneck[mask].quantile(torch.tensor([.25,.5,.75])).tolist() if n else [],'gap_neck_minus_pocket_mean':float((newneck[mask]-neck[mask]).mean()) if n else None}
    report['datasets'][dataset]=groups
write('diagnostics/i76-shared-opening.json',report);print('SHARED_OPENING',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i76-shared-opening-natural-groups','source':__file__,'source_hash':sha(__file__),'inputs':{**{n:sha('cache/'+n+'.pt') for n in ['i59-centered-parity-practice','i59-centered-parity-development','i64-opposed-coincidence-practice','i65-opposed-gap-readout-development','i72-absolute-neck-synthetic','i76-gap-neck-synthetic']},**{n:sha('diagnostics/'+n+'.pt') for n in ['i61-pocket-ablation-practice','i61-pocket-ablation-development']}},'new_model_evaluations':0,'cached_score_operations':'Existing predictions define pocket rescue/regression cohorts; compare fixed anatomical feature values only. Synthetic new probe separately recorded. No edited logits or candidate selection.'});write(p,rows)
it.finish(it.base,'Shared-opening capacity diagnosis: known narrow-gap feature tested on same neck controls72 and exact current pocket-benefit cohorts. No new weights or classifier readout.')
r=read('research-state.json');r.update(iteration=76,next_iteration=77,incumbent='iter-76.pt',incumbent_hash=sha('iter-76.pt'),updated_unix=time.time(),next='Inspect76 whether narrow-gap feature can retain selected pocket benefits and serve trouser gaps with one channel. No top-gap readout unless natural pocket-rescue and false-top groups support sharing; no gain/location sweep. 75 saturation rescuedshirts/lostcoats have almost identical16channel changes and meanbrightness.4628/.4650, so no restricted brightness route justified.');write('research-state.json',r)
