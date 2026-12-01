from lab import *
check_open()
current=state('iter-87.pt');feature=state('i66-positive-opposed-gap-component.pt');used=torch.where(feature['conv2.weight'][4].abs().sum((1,2))>0)[0].tolist()
for k in used:
    assert torch.equal(current['conv1.weight'][k],feature['conv1.weight'][k]);assert torch.equal(current['conv1.bias'][k],feature['conv1.bias'][k])
report={'scope':'Distinct anatomy from87c: drawstring/backpack straps alongside the front panel may form narrow dark separations that differ from shirt sleeves. Inspect already-computed fixed64/66 opposed-edge gap over pooled rows1:5 at outercolumns0 and4, mean of8 cells. This region is fixed from the visible side straps; no threshold/gain/location sweep, new feature execution or classifier scoring. Both currently selected pocket readouts would be lost if channel4 were replaced; any realization must explicitly pay that capacity cost.','used_first_channels':used,'datasets':{}}
inputs={'current_checkpoint':sha('iter-87.pt'),'feature_checkpoint':sha('i66-positive-opposed-gap-component.pt')}
for name in ['practice','development']:
    ref=cached('i84-centered-forefoot-'+name);a=cached('i66-positive-gap-'+name);assert torch.equal(a['ids'],ref['ids']);y=ref['y'];pred=ref['z'].argmax(1);f=a['b'][:,4];v=f[:,1:5][:,:,[0,4]].mean((1,2));left=f[:,1:5,0].mean(1);right=f[:,1:5,4].mean(1);values=ref['z'].topk(2,dim=1).values;margin=values[:,0]-values[:,1]
    masks={'correct_bag':(y==8)&(pred==8),'bag_as_shirt':(y==8)&(pred==6),'shirt_as_bag':(y==6)&(pred==8),'bag_as_other':(y==8)&(pred!=8),'other_as_bag':(y!=8)&(pred==8),'confident_bag_as_shirt':(y==8)&(pred==6)&(margin>=2),'confident_shirt_as_bag':(y==6)&(pred==8)&(margin>=2)};groups={}
    for label,m in masks.items():
        vv=v[m];groups[label]={'count':int(m.sum()),'side_gap_mean':float(vv.mean()) if len(vv) else None,'active_count':int((vv>0).sum()),'both_sides_active_count':int(((left[m]>0)&(right[m]>0)).sum()),'quartiles':vv.quantile(torch.tensor([.25,.5,.75,.9])).tolist() if len(vv) else [],'first8_ids':ref['ids'][m][:8].tolist(),'first8_values':vv[:8].tolist()}
    near=(pred!=8)&(ref['z'].max(1).values-ref['z'][:,8]<1);groups['non_bag_winners_within_one_margin']={LABELS[c]:{'count':int((near&(y==c)).sum()),'mean':float(v[near&(y==c)].mean()) if (near&(y==c)).any() else None} for c in range(10)}
    report['datasets'][name]=groups;inputs[name+'_current_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt');inputs[name+'_gap_cache']=sha('cache/i66-positive-gap-'+name+'.pt')
write('diagnostics/i87e-side-strap-gap.json',report);print('SIDE_STRAP_GAP',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i87e-side-strap-gap','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Existing fixed narrow-gap feature at one anatomically specified side-strap region, current84 cohorts only. No edited logits, classifier trial or fitting.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect87e side-strap gaps on backpack-as-shirt versus shirt-as-bag errors.87d bothfixedgapfeatures absent on mosthigh-marginoveralls; no trouserreadout. Forbaggap reuse, any physical model must pay bothcurrentpocketreadout losses or a real extra-channel cost; no location/gain sweep. Current84 remains selected through87.')
write('research-state.json',r)
