from lab import *
check_open()
s=state('iter-87.pt');h=s['head.weight'].view(10,16,5,5);hc=h-h.mean(0,keepdim=True)
g1=s['conv1.weight'].abs().sum((1,2,3));g2=(s['conv2.weight'].abs().sum((2,3))*g1[None,:]).sum(1)
# ReLU/maxpool are nonexpansive in L-infinity. This is a conservative bound
# for each ORIGINAL class-minus-common-head direction. It is invariant under
# positive hidden-channel rescaling with inverse downstream compensation.
path_bound=(hc.abs()*g2[None,:,None,None]).sum((1,2,3));scale=path_bound.mean()/path_bound
report={'scope':'Parameter-only class-direction sensitivity diagnosis. Remove the common class head, then propagate absolute kernel gains to bound each original contrastive head direction in input L-infinity norm. These are conservative bounds, not observed gradients or robust certificates. Proposed single normalization would use mean(bound)/bound, fixed from weights only, with exact unconditional mean-logit preservation; no candidate scores yet and no search over norm definitions or strengths. Hidden-channel positive rescalings cancel between adjacent layers, unlike raw head-row norms. After classwise rescaling the common head can change, so this does not claim equal final pairwise Lipschitz constants.','class_direction_bounds':path_bound.tolist(),'fixed_mean_bound_scales':scale.tolist(),'centered_head_l2':hc.flatten(1).norm(dim=1).tolist(),'datasets':{}}
inputs={'checkpoint':sha('iter-87.pt')}
for name in ['practice','development']:
    a=cached('i84-centered-forefoot-'+name);z=a['z'];y=a['y'];pred=z.argmax(1);values=z.topk(2,dim=1).values;margin=values[:,0]-values[:,1];groups={}
    for c in range(10):
        true=y==c;called=pred==c;false=called&~true;missed=true&~called
        groups[LABELS[c]]={'true_count':int(true.sum()),'predicted_count':int(called.sum()),'false_positive_count':int(false.sum()),'false_negative_count':int(missed.sum()),'mean_true_logit':float(z[true,c].mean()),'mean_false_positive_margin':float(margin[false].mean()) if false.any() else None,'confident_false_positives':int((false&(margin>=2)).sum())}
    report['datasets'][name]=groups;inputs[name+'_current_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt')
write('diagnostics/i87f-class-path-sensitivity.json',report);print('CLASS_PATH_SENSITIVITY',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i87f-class-path-sensitivity','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Existing class counts/margins and fixed parameter-only absolute-path bounds. No proposed class scores, fitted coefficient, norm search or selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect87f parameter-only class-path sensitivity and existing over/undercalling before considering the one predeclared bound-normalization with exact unconditional mean preservation. No norm/strength sweep.87e bag sidegap means .02206missedbags/.02174falsebags and weak near-boundary evidence; no newreadout. Current84 remains selected through87;87audits passed69formulas/196probes/54bindings and132cachefiles hashverified18:30UTC, later87c-fanalyses pendingnextbindingaudit.')
write('research-state.json',r)
