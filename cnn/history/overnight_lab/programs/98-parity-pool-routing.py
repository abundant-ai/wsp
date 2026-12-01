from lab import *
it=Iteration(98,__file__)
oldstate=state('iter-36.pt');newstate=state('iter-59.pt')
assert torch.equal(newstate['conv1.bias'],oldstate['conv1.bias'])
assert torch.equal(newstate['conv1.weight'][5],(oldstate['conv1.weight'][5]+oldstate['conv1.weight'][5].flip((-1,-2)))/2)
report={'scope':'Mechanism audit of already accepted36-to59 symmetry change. Capture actual channel5 post-ReLU maps and first-pool indices from original operations during four logged full forwards. Decompose pooled feature change into activation change at the OLD winner and nonnegative gain from choosing the NEW winner. Zero-valued ties are separated from active switches. This is an exact feature identity, not a route-ablated classifier, new candidate, fit or selection;59 also preserves unconditional mean logits via head biases.','datasets':{}}
inputs={'stage36':sha('iter-36.pt'),'stage59':sha('iter-59.pt'),'retained_current':sha(it.base)}
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');captures={};outputs={}
    for stage,checkpoint,reference in [('old','iter-36.pt','i36-pocket-top-'+name),('new','iter-59.pt','i59-centered-parity-'+name)]:
        indices=[];values=[];maps=[];original_pool=F.max_pool2d
        def pool_with_indices(x,*args,**kwargs):
            if x.ndim==4 and x.shape[1:]==(8,26,26):
                assert 'return_indices' not in kwargs
                pooled,ix=original_pool(x,*args,**kwargs,return_indices=True);indices.append(ix[:,5].cpu());values.append(pooled[:,5].cpu())
                if stage=='new':maps.append(x[:,5].cpu())
                return pooled
            return original_pool(x,*args,**kwargs)
        try:
            F.max_pool2d=pool_with_indices;out=it.probe(checkpoint,tag='parity-pool-'+stage+'-'+name,ids=torch.arange(n))
        finally:F.max_pool2d=original_pool
        ref=diag(reference);assert torch.equal(out['z'],ref['z']);outputs[stage]=ref;captures[stage]={'indices':torch.cat(indices),'values':torch.cat(values)}
        if stage=='new':captures[stage]['maps']=torch.cat(maps)
        inputs[name+'_'+stage+'_logits']=sha('diagnostics/'+reference+'.pt')
    old,new=captures['old'],captures['new'];at_old=new['maps'].flatten(1).gather(1,old['indices'].flatten(1)).view(n,13,13)
    direct=at_old-old['values'];routing=new['values']-at_old;delta=new['values']-old['values'];err=(delta-direct-routing).abs();bound=4*torch.finfo(torch.float32).eps*(old['values'].abs()+new['values'].abs()+at_old.abs())+torch.finfo(torch.float32).eps
    assert bool((err<=bound).all()) and float(routing.min())>=0
    switched=old['indices']!=new['indices'];active=(old['values']>0)|(new['values']>0);y=outputs['old']['y'];oc=outputs['old']['z'].argmax(1)==y;nc=outputs['new']['z'].argmax(1)==y
    stats={'mean_feature_delta':delta.mean((1,2)),'mean_fixed_winner_change':direct.mean((1,2)),'mean_routing_gain':routing.mean((1,2)),'active_switch_fraction_all_cells':(switched&active).float().mean((1,2)),'activation_death_fraction':((old['values']>0)&(new['values']==0)).float().mean((1,2)),'activation_birth_fraction':((old['values']==0)&(new['values']>0)).float().mean((1,2))}
    groups={}
    for label,m in [('all',torch.ones(n,dtype=torch.bool)),('both_correct',oc&nc),('rescued',~oc&nc),('regressed',oc&~nc),('both_wrong',~oc&~nc)]:
        groups[label]={'n':int(m.sum()),**{k:float(v[m].mean()) if bool(m.any()) else None for k,v in stats.items()}}
    classes={LABELS[c]:{k:float(v[y==c].mean()) for k,v in stats.items()} for c in range(10)}
    path='diagnostics/i98-parity-pool-routing-'+name+'.pt';assert not Path(path).exists();torch.save({'ids':outputs['old']['ids'],'y':y,'per_image':stats,'old_checkpoint_hash':sha('iter-36.pt'),'new_checkpoint_hash':sha('iter-59.pt'),'data_hash':sha(name+'.pt')},path);inputs[name+'_per_image_summary']=sha(path);inputs[name+'_data']=sha(name+'.pt')
    report['datasets'][name]={'old_and_new_logits_bitexact':True,'identity_max_error':float(err.max()),'bound_max':float(bound.max()),'routing_min':float(routing.min()),'active_switch_fraction':float((switched&active).sum()/active.sum()),'inactive_tie_switch_count':int((switched&~active).sum()),'groups':groups,'classes':classes};print('PARITY_POOL_ROUTING',name,json.dumps(report['datasets'][name]))
    del captures,old,new,maps
write('diagnostics/i98-parity-pool-routing.json',report)
rows=read('analysis-ledger.json');rows.append({'name':'i98-parity-pool-routing','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':'Four logged full forwards on already accepted36/59, same pool operation returning indices. No extra conv/pool execution.','cached_score_operations':'Exact pooled-feature identity and per-image/cohort summaries of observed activations; no alternative classifier outputs or fit.'});write('analysis-ledger.json',rows)
it.finish(it.base,'Exact accepted-parity first-pool decomposition: direct activation change at old winners plus nonnegative routing gain. Four reference logits bit-exact; no weight edit or selection.')
r=read('research-state.json');r.update(iteration=98,next_iteration=99,incumbent='iter-98.pt',incumbent_hash=sha('iter-98.pt'),updated_unix=time.time(),next='Interpret98 direct-versus-pool-routing decomposition of acceptedparity59 without tuning kernel/gain/threshold.97a proper scores improve but confidence ECE worsens. Current84 remains. Refresh audits through98 and73 analysis rows; no new cache files. Continue until20:27:31UTC; independent watchdog owns finalization/cleanup.');write('research-state.json',r)
