from lab import *
check_open()
report={}
for name,cache,base,candidate in [('practice','i36-pocket-top-practice','i36-pocket-top-practice','i52-bag-offset-practice'),('development','i50-pocket-footwear-development','i36-pocket-top-development','i52-bag-offset-development')]:
    a=cached(cache);old=diag(base);new=diag(candidate);y=a['y'];p=old['z'].argmax(1);q=new['z'].argmax(1);v=a['b'][:,4,1,2]
    groups={}
    for label,mask in [('rescued',(p!=y)&(q==y)),('regressed',(p==y)&(q!=y)),('changed_still_wrong',(p!=y)&(q!=y)&(p!=q))]:
        groups[label]={'count':int(mask.sum()),'pocket_mean':float(v[mask].mean()) if mask.any() else None,'pocket_values':v[mask].tolist(),'ids':a['ids'][mask].tolist(),'truth':y[mask].tolist(),'before':p[mask].tolist(),'after':q[mask].tolist()}
    report[name]=groups
write('diagnostics/i52b-bag-offset-feature-audit.json',report);print('BAG_OFFSET_FEATURES',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i52b-bag-offset-feature-audit','source':__file__,'source_hash':sha(__file__),'inputs':{n:sha('diagnostics/'+n+'.pt') for n in ['i36-pocket-top-practice','i36-pocket-top-development','i52-bag-offset-practice','i52-bag-offset-development']},'activation_inputs':{n:sha('cache/'+n+'.pt') for n in ['i36-pocket-top-practice','i50-pocket-footwear-development']},'new_model_evaluations':0,'cached_score_operations':'Paired changed-image identification on completed fixed control and existing pocket values only; no new candidate scoring.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Bag offset52 rejected: -4 confirmation examples, +4 development. Inspect52b whether pocket handle response separates offset rescues from regressions before considering a combined fixed feature/bias rule. Do not sweep gains or offsets; if overlap persists, leave this branch. Incumbent remains36 through52. Formula/provenance audits last completed through51; candidate52 needs next audit.');write('research-state.json',r)
