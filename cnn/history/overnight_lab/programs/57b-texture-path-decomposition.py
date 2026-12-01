from lab import *
check_open()
s=state('iter-57.pt');h=s['head.weight'].view(10,16,5,5);report={}
for name,oldcache,newcache in [('practice','i36-pocket-top-practice','i55-texture-disconnect-practice'),('development','i50-pocket-footwear-development','i55-texture-disconnect-development')]:
    old=cached(oldcache);new=cached(newcache);y=old['y'];op=old['z'].argmax(1);np=new['z'].argmax(1);delta=new['b']-old['b'];own=(delta*h[0]).sum((2,3))
    groups={}
    masks={'rescued_true_top':(y==0)&(op!=0)&(np==0),'regressed_true_top':(y==0)&(op==0)&(np!=0),'new_false_top':(y!=0)&(op!=0)&(np==0),'corrected_false_top':(y!=0)&(op==0)&(np==y)}
    for label,mask in masks.items():
        ids=torch.where(mask)[0]
        if not len(ids):groups[label]={'count':0};continue
        rival=op[ids] if label=='rescued_true_top' else np[ids] if label=='regressed_true_top' else y[ids]
        rival_delta=(delta[ids]*h[rival]).sum((2,3));margin_delta=own[ids]-rival_delta
        groups[label]={'count':len(ids),'own_top_logit_change_mean':float(own[ids].sum(1).mean()),'rival_logit_change_mean':float(rival_delta.sum(1).mean()),'top_channel_changes':own[ids].mean(0).tolist(),'rival_channel_changes':rival_delta.mean(0).tolist(),'margin_channel_changes':margin_delta.mean(0).tolist(),'ids':old['ids'][ids].tolist()}
    report[name]={'groups':groups,'logit_decomposition_max_error':float((own.sum(1)-(new['z'][:,0]-old['z'][:,0])).abs().max())}
write('diagnostics/i57b-texture-path-decomposition.json',report);print('TEXTURE_PATH_DECOMPOSITION',json.dumps({name:{k:({g:{a:b for a,b in v.items() if a!='ids'} for g,v in value.items()} if k=='groups' else value) for k,value in dataset.items()} for name,dataset in report.items()}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i57b-texture-path-decomposition','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-57.pt'),**{n:sha('cache/'+n+'.pt') for n in ['i36-pocket-top-practice','i50-pocket-footwear-development','i55-texture-disconnect-practice','i55-texture-disconnect-development']}},'new_model_evaluations':0,'cached_score_operations':'Exact per-channel decomposition of already observed55-minus-selected logits on documented groups; no new edited scores or candidate accuracy computed.'});write(p,rows)
r=read('research-state.json');prefix=read('diagnostics/prefix-audit.json');formula=read('diagnostics/weight-formula-audit.json');binding=read('diagnostics/analysis-binding-audit.json');assert not prefix['errors'] and not formula['errors'] and not binding['errors']
r.update(updated_unix=time.time(),iteration=57,next_iteration=58,incumbent='iter-57.pt',incumbent_hash=sha('iter-57.pt'))
r['audits']={'formula_candidates':formula['verified_candidates'],'formula_errors':formula['errors'],'prefix_through':prefix['through_iteration'],'probes':prefix['probes'],'image_evaluations':prefix['image_evaluations'],'prefix_errors':prefix['errors'],'analysis_binding_rows':binding['analysis_rows'],'analysis_binding_errors':binding['errors'],'analysis_binding_scope':'Sources and declared hash bindings only; through52e, new57b pending next audit.','compact_inputs':'Source-bound means53/55 added; portable weight audit supports both.'}
r['next']='Inspect57b texture-path decomposition. Global texture5 disconnection harms sandals/shirts but gains67true tops; determine whether this comes from top score or rival scores before proposing any class-specific route. Existing B2 is right-sleeve-ending and B12 neckline from atlas50b. A duplicated texture-free feature would require paying measured B3/B14 consolidation49 cost, with unchanged inherited head weights and explicit mean correction; no candidate yet and no automatic channel/gain search. Current incumbent36 remains unchanged through57.'
write('research-state.json',r)
