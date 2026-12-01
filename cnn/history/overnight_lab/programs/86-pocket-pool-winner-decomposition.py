from lab import *
it=Iteration(86,__file__)
s=state(it.base);dc3=s['conv1.weight'][3].sum();assert torch.equal(s['conv1.weight'],state('iter-84.pt')['conv1.weight'])
report={'scope':'Exact existing pocket4 decomposition at its actual maxpool-winning preactivations. Lateral concavity=(left+right-2center)/(3*brightnessDC); vertical=(below-center)/(3*brightnessDC); active response=lateral+vertical-.1. Capture indices by requesting them from the same maxpool operation used in the logged forward, without extra convolution or pool execution. No candidate or new readout scoring.','datasets':{}}
inputs={'checkpoint':sha(it.base)}
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');tag='i84-centered-forefoot-'+name;ref=cached(tag);indices=[];values=[];original_pool=F.max_pool2d
    def pool_with_indices(x,*args,**kwargs):
        if x.ndim==4 and x.shape[1:]==(16,11,11):
            assert 'return_indices' not in kwargs
            pooled,ix=original_pool(x,*args,**kwargs,return_indices=True)
            indices.append(ix[:,4].cpu());values.append(pooled[:,4].cpu());return pooled
        return original_pool(x,*args,**kwargs)
    try:
        F.max_pool2d=pool_with_indices
        out=it.probe(tag='pocket-pool-winners-'+name,ids=torch.arange(n),cache=tag)
    finally:F.max_pool2d=original_pool
    ix=torch.cat(indices);value=torch.cat(values);assert ix.shape==(n,5,5);assert torch.equal(value,ref['b'][:,4]);assert torch.equal(out['z'],ref['z'])
    f=ref['a'][:,3].flatten(1);r=ix//11;c=ix%11
    def sample(dr,dc):return f.gather(1,((r+dr)*13+c+dc).flatten(1)).view(n,5,5)
    left=sample(0,0);center=sample(0,1);right=sample(0,2);below=sample(2,1);active=value>0
    lateral=(left+right-2*center)/(3*dc3);vertical=(below-center)/(3*dc3);offset=-.1*active.float();lateral*=active;vertical*=active
    err=float((lateral+vertical+offset-value).abs().max());assert err<2e-6
    path='diagnostics/i86-pocket-pool-decomposition-'+name+'.pt';assert not Path(path).exists();torch.save({'ids':ref['ids'],'pool_indices':ix,'pocket':value,'active_lateral':lateral,'active_vertical':vertical,'active_threshold':offset,'checkpoint':it.base,'checkpoint_hash':sha(it.base),'data_hash':sha(name+'.pt')},path)
    old=diag('i59-centered-parity-'+name);y=ref['y'];op=old['z'].argmax(1);np=ref['z'].argmax(1);rescued=(op!=y)&(np==y);regressed=(op==y)&(np!=y)
    fields={'cue':value[:,2:4,1:3].mean((1,2)),'lateral':lateral[:,2:4,1:3].mean((1,2)),'vertical':vertical[:,2:4,1:3].mean((1,2)),'threshold':offset[:,2:4,1:3].mean((1,2))};groups={}
    masks={'84_rescued_sandal':rescued&(y==5),'84_regressed_other':regressed&(y!=5),'84_regressed_sandal':regressed&(y==5),'current_missed_sandal_as_sneaker':(y==5)&(np==7),'current_false_sandal_sneaker':(y==7)&(np==5),'current_missed_sandal_as_boot':(y==5)&(np==9),'current_false_sandal_boot':(y==9)&(np==5)}
    for label,m in masks.items():groups[label]={'count':int(m.sum()),**{k:float(v[m].mean()) if m.any() else None for k,v in fields.items()},'component_records':[{'id':int(ref['ids'][i]),'truth':int(y[i]),**{k:float(v[i]) for k,v in fields.items()}} for i in torch.where(m)[0]] if label.startswith('84_') else []}
    report['datasets'][name]={'feature_and_logits_bitexact':True,'decomposition_max_error':err,'groups':groups};inputs[name+'_current_cache']=sha('cache/'+tag+'.pt');inputs[name+'_previous_logits']=sha('diagnostics/i59-centered-parity-'+name+'.pt');inputs[name+'_pool_decomposition']=sha(path)
write('diagnostics/i86-pocket-pool-winner-report.json',report);print('POOL_WINNER_DECOMPOSITION',json.dumps({name:{**r,'groups':{k:{a:b for a,b in g.items() if a!='component_records'} for k,g in r['groups'].items()}} for name,r in report['datasets'].items()}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i86-pocket-pool-winner-decomposition','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':'Two logged current-model partial-forward probes capture pool indices using the original single maxpool execution; no extra convolution or pool forwards.','cached_score_operations':'Exact linear-term decomposition of already-measured pocket activations at captured winners, using current cachedA3. No alternative classifier scores or fit.'});write(p,rows)
it.finish(it.base,'Diagnostic exact selected-pocket lateral/vertical/threshold decomposition at actual maxpool winners. Forward features/logits match current84 bitexact. No weight edit or selection.')
r=read('research-state.json');r.update(iteration=86,next_iteration=87,incumbent='iter-86.pt',incumbent_hash=sha('iter-86.pt'),updated_unix=time.time(),next='Inspect86 pocket lateral-concavity versus vertical-gradient decomposition on actual84rescues/regressions and currenthardshoe groups. Decide from measuredterms whether a distinct spatialconstraint is justified; no gain/location/offset sweep.85 monotonebrightness meancontrol lost6confirmation/5development despite fixedmonotonicity, closefamily. Current84 stillselected; currentreferences84,59Acompatible.');write('research-state.json',r)
