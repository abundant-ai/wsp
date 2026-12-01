from lab import *
check_open()
report={}
for dataset,tag in [('practice','i59-centered-parity-practice'),('development','i59-centered-parity-development')]:
    a=cached(tag);b=a['b'][:,14];f=b[:,4,0]+b[:,4,4]-b[:,2,0]-b[:,2,4];y=a['y'];pred=a['z'].argmax(1);groups={}
    for true,called in [(4,4),(4,0),(0,4),(4,2),(2,4),(4,3),(3,4),(4,6),(6,4),(3,3),(3,0),(0,3),(3,6),(6,3)]:
        mask=(y==true)&(pred==called);v=f[mask]
        near=mask&((a['z'][:,true]-a['z'][:,called]).abs()<1) if true!=called else mask
        groups[f'{LABELS[true]}_as_{LABELS[called]}']={'count':int(mask.sum()),'mean':float(v.mean()) if len(v) else None,'quartiles':v.quantile(torch.tensor([.25,.5,.75])).tolist() if len(v) else [],'near_count':int(near.sum()),'near_mean':float(f[near].mean()) if near.any() else None}
    # Pre-existing dress-versus-best-alternative margin, no edited score trials.
    other=a['z'].clone();other[:,3]=-torch.inf;margin=a['z'][:,3]-other.max(1).values
    for label,mask in [('false_dress',(pred==3)&(y!=3)),('missed_dress',(pred!=3)&(y==3)),('near_false_dress',(pred==3)&(y!=3)&(margin<1)),('near_correct_dress',(pred==3)&(y==3)&(margin<1))]:
        groups[label]={'count':int(mask.sum()),'mean':float(f[mask].mean()) if mask.any() else None,'quartiles':f[mask].quantile(torch.tensor([.25,.5,.75])).tolist() if mask.any() else []}
    report[dataset]=groups
write('diagnostics/i70c-flare-boundaries.json',report);print('FLARE_BOUNDARIES',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i70c-flare-boundary-check','source':__file__,'source_hash':sha(__file__),'inputs':{name:sha('cache/'+name+'.pt') for name in ['i59-centered-parity-practice','i59-centered-parity-development']},'new_model_evaluations':0,'cached_score_operations':'Same fixed70b geometric contrast across all major coat boundaries and fixed absolute margin<1 cohorts. No edited logits or candidate selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect70c whether apparent coat/dress flare separation survives other coat boundaries and near-boundary false dresses. 70b top/dress flare reinforces errors (missedtops development+.4766 vs correctdress+.0976); no top/dress readout. No candidate authored from flare.');write('research-state.json',r)
