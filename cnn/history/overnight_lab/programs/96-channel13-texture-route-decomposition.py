from lab import *
it=Iteration(96,__file__)
s=state(it.base);w=s['conv2.weight'][13];bias=s['conv2.bias'][13];h=s['head.weight'].view(10,16,5,5);hw=h[8,13]-h[6,13];reference=cached('i84-centered-forefoot-development');mean_a5=reference['a'][:,5].mean();mean_b13=reference['b'][:,13].mean(0);del reference
report={'scope':'Existingchannel13 textureinput5 contribution at actualmaxpoolwinning preactivations. Requestindices fromthe samepool operation in eachloggedcurrent-model partialforward; noextra conv/pool execution. Reconstructall72weightedinputterms tocheckattribution andisolate centeredA5route. Fixedwinner/activegate decomposition isnot theoutputof a route-ablatedmodel: changingtheroute canchangepoolwinners andReLUgates. No newweights, counterfactualclassifierscores, gradient, coefficientfit orselection.','unconditional_a5_mean':float(mean_a5),'datasets':{}}
inputs={'checkpoint':sha(it.base)}
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');tag='i84-centered-forefoot-'+name;ref=cached(tag);indices=[];values=[];original_pool=F.max_pool2d
    def pool_with_indices(x,*args,**kwargs):
        if x.ndim==4 and x.shape[1:]==(16,11,11):
            assert 'return_indices' not in kwargs
            pooled,ix=original_pool(x,*args,**kwargs,return_indices=True);indices.append(ix[:,13].cpu());values.append(pooled[:,13].cpu());return pooled
        return original_pool(x,*args,**kwargs)
    try:
        F.max_pool2d=pool_with_indices;out=it.probe(tag='channel13-winners-'+name,ids=torch.arange(n),cache=tag)
    finally:F.max_pool2d=original_pool
    ix=torch.cat(indices);value=torch.cat(values);assert torch.equal(value,ref['b'][:,13]) and torch.equal(out['z'],ref['z']);r=ix//11;c=ix%11;total=torch.full_like(value,float(bias));absolute=torch.full_like(value,float(bias.abs()));route5=torch.zeros_like(value)
    for channel in range(8):
        a=ref['a'][:,channel].flatten(1)
        for dy in range(3):
            for dx in range(3):
                sample=a.gather(1,((r+dy)*13+c+dx).flatten(1)).view(n,5,5);term=sample*w[channel,dy,dx];total+=term;absolute+=term.abs()
                if channel==5:route5+=term
    eps=torch.finfo(torch.float32).eps;gamma=145*eps/(1-145*eps);bound=2*gamma*absolute+eps;error=(total.relu()-value).abs();assert bool((error<=bound).all())
    active=value>0;centered5=(route5-mean_a5*w[5].sum())*active;path_margin=(centered5*hw).sum((1,2));full_margin=((value-mean_b13)*hw).sum((1,2));z=ref['z'];y=ref['y'];pred=z.argmax(1);runner=z.argsort(dim=1,descending=True,stable=True)[:,1];margin=z[:,8]-z[:,6]
    masks={'near_correct_bag':(y==8)&(pred==8)&(runner==6)&(margin<1),'near_false_bag_shirt':(y==6)&(pred==8)&(margin<1),'near_missed_bag_as_shirt':(y==8)&(pred==6)&(margin>-1),'near_correct_shirt':(y==6)&(pred==6)&(runner==8)&(margin>-1),'all_bag_as_shirt':(y==8)&(pred==6),'all_shirt_as_bag':(y==6)&(pred==8)};groups={}
    for label,m in masks.items():
        v=path_margin[m];groups[label]={'count':int(m.sum()),'mean_total_class_margin':float(margin[m].mean()) if len(v) else None,'mean_centered_channel13_margin':float(full_margin[m].mean()) if len(v) else None,'mean_centered_texture_route_margin':float(v.mean()) if len(v) else None,'texture_route_quartiles':v.quantile(torch.tensor([.25,.5,.75])).tolist() if len(v) else [],'first8_ids':ref['ids'][m][:8].tolist(),'first8_route_margins':v[:8].tolist()}
    path='diagnostics/i96-channel13-texture-route-'+name+'.pt';assert not Path(path).exists();torch.save({'ids':ref['ids'],'y':y,'pool_indices13':ix,'channel13':value,'active_centered_texture_route':centered5,'checkpoint':it.base,'checkpoint_hash':sha(it.base),'data_hash':sha(name+'.pt')},path)
    report['datasets'][name]={'feature_and_logits_bitexact':True,'decomposition_max_error':float(error.max()),'roundoff_bound_max':float(bound.max()),'max_error_bound_ratio':float((error/bound).max()),'channel13_positive_fraction':float(active.float().mean()),'groups':groups};inputs[name+'_current_cache']=sha('cache/'+tag+'.pt');inputs[name+'_route_decomposition']=sha(path);print('CHANNEL13_TEXTURE_ROUTE',name,json.dumps(report['datasets'][name]))
write('diagnostics/i96-channel13-texture-route-report.json',report)
p=Path('analysis-ledger.json');rows=read(p);rows.append({'name':'i96-channel13-texture-route-decomposition','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':'Two logged current-model partialforward probes, capturingindices fromoriginalsinglepool execution. Noextra conv/pool forward.','cached_score_operations':'Existing72term linear decomposition at actualpoolwinners andcenteredA5route contribution only; noablatedclassifier scores orgradients. Fixedwinner attributiondoesnotpredictnewwinner behavior.'});write(p,rows)
it.finish(it.base,'Diagnosticchannel13 texture-route decomposition. Originalfeatures/logitsbitexact; all72terms reconstructwithin explicitfloat32roundoffbound. No weights orselection.')
r=read('research-state.json');r.update(iteration=96,next_iteration=97,incumbent='iter-96.pt',incumbent_hash=sha('iter-96.pt'),updated_unix=time.time(),next='Inspect96 texture5-to-B13 route atactualpoolwinners beforeanystructuralablation.95a wholechannel13 supportsnearcorrectbags aboutasmuchasfalsebags; no wholechannelremoval. Ifpathdoesnotseparateactualgroups, leavebranchwithouttryingotherchannels/routes. Current84 retained; allmodel/newrouteoutputsneednextauditandregularbackup. No newactivationcache files.')
write('research-state.json',r)
