from lab import *
check_open()
current=state('iter-61.pt');old=diag('i36-pocket-top-development');new=diag('i59-centered-parity-development');y=old['y'];op=old['z'].argmax(1);np=new['z'].argmax(1)
masks={'parity_lost_boot_to_sneaker':(y==9)&(op==9)&(np==7),'parity_rescued_sneaker_from_boot':(y==7)&(op==9)&(np==7),'current_correct_sneaker':(y==7)&(np==7),'current_missed_boot_as_sneaker':(y==9)&(np==7)}
report={}
for label,checkpoint,cache in [('original_cavity','i42-disconnected-edge-cavity.pt','i54-original-cavity-feature-development'),('inverse_cavity','i56-disconnected-inverse-brightness-cavity.pt','i56-inverse-cavity-development')]:
    source=state(checkpoint);used=torch.where(source['conv2.weight'][4].abs().sum((1,2))>0)[0].tolist()
    # Full old A caches are invalid for the current model. Only this saved B4
    # feature is reused for statistics: every first-layer input it uses is exact.
    for k in used:
        assert torch.equal(current['conv1.weight'][k],source['conv1.weight'][k])
        assert torch.equal(current['conv1.bias'][k],source['conv1.bias'][k])
    assert 5 not in used
    features=cached(cache);assert torch.equal(features['ids'],new['ids']);v=features['b'][:,4,3:,3:].sum((1,2));groups={}
    for name,mask in masks.items():
        groups[name]={'count':int(mask.sum()),'mean':float(v[mask].mean()) if mask.any() else None,'active_count':int((v[mask]>0).sum()),'quantiles':v[mask].quantile(torch.tensor([.25,.5,.75,.9])).tolist() if mask.any() else []}
        if name.startswith('parity_'):groups[name].update(ids=new['ids'][mask].tolist(),values=v[mask].tolist())
    report[label]={'used_first_channels':used,'cache_feature_compatibility':'Only isolated B4 feature reused for statistics; all its input kernels/biases equal current. No old full A cache used for current model execution.','groups':groups}
write('diagnostics/i61b-parity-footwear-interactions.json',report);print('PARITY_FOOTWEAR_INTERACTIONS',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i61b-parity-footwear-interactions','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-61.pt'),**{n:sha('cache/'+n+'.pt') for n in ['i54-original-cavity-feature-development','i56-inverse-cavity-development']},**{n:sha('diagnostics/'+n+'.pt') for n in ['i36-pocket-top-development','i59-centered-parity-development']},'original_feature_checkpoint':sha('i42-disconnected-edge-cavity.pt'),'inverse_feature_checkpoint':sha('i56-disconnected-inverse-brightness-cavity.pt')},'new_model_evaluations':0,'cached_score_operations':'Previously computed isolated-feature values on newly documented prediction groups; compatibility asserted by used first-layer channels. No edited scores or candidate selection.'});write(p,rows)
r=read('research-state.json');prefix=read('diagnostics/prefix-audit.json');formula=read('diagnostics/weight-formula-audit.json');binding=read('diagnostics/analysis-binding-audit.json');assert not prefix['errors'] and not formula['errors'] and not binding['errors']
r['audits']={'formula_candidates':formula['verified_candidates'],'formula_errors':formula['errors'],'prefix_through':prefix['through_iteration'],'probes':prefix['probes'],'image_evaluations':prefix['image_evaluations'],'prefix_errors':prefix['errors'],'analysis_binding_rows':binding['analysis_rows'],'analysis_binding_errors':binding['errors'],'analysis_binding_scope':'Through59b; new61b pending next binding audit. Sources/declared hashes only.','compact_inputs':'Portable means through59 source-bound and supported.'}
r.update(updated_unix=time.time(),next='Inspect61b whether existing heel cues actually distinguish new parity boot losses from rescued sneakers. Isolated cue caches are compatible by asserted input-channel identity, but full old A caches remain invalid for current model. Do not transplant an old failed readout just because class counts changed; require specific evidence. Current selected59 retained through61; pocket removal lost1confirmation/5development and was rejected.')
write('research-state.json',r)
