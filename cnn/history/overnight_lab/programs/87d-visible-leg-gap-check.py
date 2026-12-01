from lab import *
check_open()
current=state('iter-87.pt');sources={'narrow_opposed_edges':('i66-positive-gap-','i66-positive-opposed-gap-component.pt'),'lateral_brightness':('i87-lateral-pocket-','i87-disconnected-lateral-pocket-component.pt')};report={'scope':'Atlas87c shows visible leg splits in confidently miscalled overalls. Compare two already-computed, fixed gap features at the same previously declared lower-three center cells; no new threshold/location/gain, classifier score or fitting. Current84 labels/predictions define cohorts; used first-layer inputs are checked before isolated B4 reuse. This diagnoses availability, not a readout trial.','datasets':{}}
inputs={'current_checkpoint':sha('iter-87.pt')}
for name in ['practice','development']:
    ref=cached('i84-centered-forefoot-'+name);y=ref['y'];z=ref['z'];pred=z.argmax(1);values=z.topk(2,dim=1).values;margin=values[:,0]-values[:,1]
    masks={'trouser_as_dress':(y==1)&(pred==3),'dress_as_trouser':(y==3)&(pred==1),'confident_trouser_as_dress':(y==1)&(pred==3)&(margin>=2),'confident_dress_as_trouser':(y==3)&(pred==1)&(margin>=2),'correct_trouser':(y==1)&(pred==1),'correct_dress':(y==3)&(pred==3)};r={}
    for label,(prefix,checkpoint) in sources.items():
        source=state(checkpoint);used=torch.where(source['conv2.weight'][4].abs().sum((1,2))>0)[0].tolist()
        for k in used:
            assert torch.equal(current['conv1.weight'][k],source['conv1.weight'][k]);assert torch.equal(current['conv1.bias'][k],source['conv1.bias'][k])
        a=cached(prefix+name);assert torch.equal(a['ids'],ref['ids']);v=a['b'][:,4,2:5,2].mean(1);groups={}
        for group,m in masks.items():
            vv=v[m];groups[group]={'count':int(m.sum()),'mean':float(vv.mean()) if len(vv) else None,'active_count':int((vv>0).sum()),'quartiles':vv.quantile(torch.tensor([.25,.5,.75,.9])).tolist() if len(vv) else [],'first8_ids':ref['ids'][m][:8].tolist(),'first8_values':vv[:8].tolist()}
        r[label]={'used_first_channels':used,'groups':groups};inputs[name+'_'+label]=sha('cache/'+prefix+name+'.pt');inputs[label+'_checkpoint']=sha(checkpoint)
    report['datasets'][name]=r;inputs[name+'_current_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt')
write('diagnostics/i87d-visible-leg-gap-check.json',report);print('VISIBLE_LEG_GAP',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i87d-visible-leg-gap-check','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Two existing isolated gap features at one established anatomical readout region, under current84 error cohorts. No classifier trial, chosen coefficient or new feature execution.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect87d whether fixed87 lateral gap actually reaches the confidently wrong overalls in87c versus earlier66 narrowgap, using unchanged lowerthree-center region. No threshold/gain/location sweep. If it is absent or does not separate hard dresses, close; if promising, any physical reuse must pay loss of currentneck+forefootpocket or a realcapacitycost. Current84 remains through87.')
write('research-state.json',r)
