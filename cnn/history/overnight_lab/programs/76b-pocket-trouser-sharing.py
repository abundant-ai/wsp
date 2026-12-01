from lab import *
check_open()
report={'feature':'Same existing selected pocket channel4, fixed mean of rows2:5 at center column2. Tests reverse sharing: retain upper-neck top readout, potentially reuse lower dark-opening response for trousers. Original positive-only gap66 geometry/gain would be retained if justified; no absence penalty or tuning.','datasets':{}}
for name,base_tag,gap_tag,off_tag,readout_tag in [('practice','i59-centered-parity-practice','i64-opposed-coincidence-practice','i61-pocket-ablation-practice','i66-positive-gap-practice'),('development','i59-centered-parity-development','i65-opposed-gap-readout-development','i61-pocket-ablation-development','i66-positive-gap-development')]:
    base=cached(base_tag);gap=cached(gap_tag);off=diag(off_tag);edited=diag(readout_tag);y=base['y'];pred=base['z'].argmax(1);pocket=base['b'][:,4,2:5,2].mean(1);narrow=gap['b'][:,4,2:5,2].mean(1)
    assert torch.equal(base['ids'],gap['ids']) and torch.equal(base['ids'],off['ids']) and torch.equal(base['ids'],edited['ids'])
    masks={}
    for true,called in [(1,1),(1,3),(3,1),(3,3),(1,4),(4,1),(0,1),(6,1)]:masks[LABELS[true]+'_as_'+LABELS[called]]=(y==true)&(pred==called)
    oldok=off['z'].argmax(1)==y;newok=edited['z'].argmax(1)==y;masks['narrow_gap_rescues']=~oldok&newok;masks['narrow_gap_regressions']=oldok&~newok
    groups={}
    for label,mask in masks.items():
        n=int(mask.sum());groups[label]={'count':n,'pocket_mean':float(pocket[mask].mean()) if n else None,'pocket_active':int((pocket[mask]>0).sum()),'pocket_quartiles':pocket[mask].quantile(torch.tensor([.25,.5,.75])).tolist() if n else [],'narrow_gap_mean':float(narrow[mask].mean()) if n else None,'pocket_minus_narrow_mean':float((pocket[mask]-narrow[mask]).mean()) if n else None}
    report['datasets'][name]=groups
write('diagnostics/i76b-pocket-trouser-sharing.json',report);print('POCKET_TROUSER_SHARING',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i76b-pocket-trouser-sharing','source':__file__,'source_hash':sha(__file__),'inputs':{**{n:sha('cache/'+n+'.pt') for n in ['i59-centered-parity-practice','i59-centered-parity-development','i64-opposed-coincidence-practice','i65-opposed-gap-readout-development']},**{n:sha('diagnostics/'+n+'.pt') for n in ['i61-pocket-ablation-practice','i61-pocket-ablation-development','i66-positive-gap-practice','i66-positive-gap-development']}},'new_model_evaluations':0,'cached_score_operations':'Fixed anatomical existing feature values and previously measured narrow-gap readout cohorts only. No edited classifier scores or candidate selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect76b reverse feature sharing: selected pocket channel lower-center response as trouser gap, retaining current neck readout without capacity cost. 76 narrow-gap-as-neck failed: inactive on11/12pocket-rescued developmenttops and all2practice rescues. No top readout on narrow gap authored.');write('research-state.json',r)
