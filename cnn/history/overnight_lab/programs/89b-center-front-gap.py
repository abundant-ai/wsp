from lab import *
check_open()
current=state('iter-89.pt');feature=state('i66-positive-opposed-gap-component.pt');used=torch.where(feature['conv2.weight'][4].abs().sum((1,2))>0)[0].tolist()
for k in used:
    assert torch.equal(current['conv1.weight'][k],feature['conv1.weight'][k]);assert torch.equal(current['conv1.bias'][k],feature['conv1.bias'][k])
report={'scope':'The confident clothing atlas shows open-front garments and printed solid fronts. A central vertical opening is a distinct anatomy cue from lower trouser splits or outer bag straps. Inspect the already computed opposed-edge narrow-gap response at torso rows1:4,column2, fixed from garment geometry. No new threshold, gain, alternate locations, edited logits, fitting or model selection. Channel4 replacement would lose both selected pocket readouts; capacity remains unpaid.','datasets':{}}
inputs={'current_checkpoint':sha('iter-89.pt'),'feature_checkpoint':sha('i66-positive-opposed-gap-component.pt'),'motivating_atlas':sha('diagnostics/i87c-confident-error-atlas.json')}
for name in ['practice','development']:
    ref=cached('i84-centered-forefoot-'+name);a=cached('i66-positive-gap-'+name);assert torch.equal(a['ids'],ref['ids']);y=ref['y'];pred=ref['z'].argmax(1);cue=a['b'][:,4,1:4,2].mean(1);groups={}
    for label,m in [('correct_coat',(y==4)&(pred==4)),('correct_pullover',(y==2)&(pred==2)),('coat_as_pullover',(y==4)&(pred==2)),('pullover_as_coat',(y==2)&(pred==4)),('shirt_as_pullover',(y==6)&(pred==2)),('pullover_as_shirt',(y==2)&(pred==6))]:
        v=cue[m];groups[label]={'count':int(m.sum()),'mean':float(v.mean()) if len(v) else None,'active_count':int((v>0).sum()),'quartiles':v.quantile(torch.tensor([.25,.5,.75,.9])).tolist() if len(v) else [],'first8_ids':ref['ids'][m][:8].tolist(),'first8_cues':v[:8].tolist()}
    report['datasets'][name]=groups;inputs[name+'_current_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt');inputs[name+'_gap_cache']=sha('cache/i66-positive-gap-'+name+'.pt')
write('diagnostics/i89b-center-front-gap.json',report);print('CENTER_FRONT_GAP',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i89b-center-front-gap','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'One geometry-fixed torso gap cue on current84 clothing error groups; no altered scores or selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect89b central torso gap cue for openfrontcoat/shirt versus pullover errors.89a backgroundbag cue fixedgain2 bound only1confirm/9dev before allregressions andcapacity; do not pursue itsrealization or tune gain. Current84 remains through89. Fresh71-formula audits underway; nextmodeliteration90.')
write('research-state.json',r)
