from lab import *
it=Iteration(69,__file__)
it.use_data('development.pt')
base=diag('i59-centered-parity-development');changed=cached('i68-paired-edge-development');raw_both=diag('i68-paired-edge-reference-development');both=diag('i68-paired-edge-development')
assert torch.equal(base['ids'],changed['ids']) and torch.equal(base['ids'],torch.arange(50000))
# Two predeclared causal components of the rejected simultaneous edit. The
# current model's head and conv2 are held fixed; only one post-C1 channel is
# replaced by its saved projected counterpart. No candidate selection.
outputs={};report={'scope':'Two-factor causal dissection of rejected68. Each single-channel counterfactual is unconditionally recentered to the same development mean logits before descriptive comparison. No intervention checkpoint is eligible for selection, no coefficient search.','components':{}}
for k in [1,6]:
    cursor=[0]
    def patch(a):
        n=len(a);start=cursor[0];cursor[0]+=n;a=a.clone();a[:,k]=changed['a'][start:start+n,k].cuda();return a
    out=it.probe(tag='edge-'+str(k)+'-only',ids=torch.arange(50000),cache='i59-centered-parity-development',intervention=('a',patch))
    assert cursor[0]==50000
    mean_delta=(out['z']-base['z']).mean(0);centered={**out,'z':out['z']-mean_delta}
    outputs[k]=out;old_ok=base['z'].argmax(1)==base['y'];new_ok=centered['z'].argmax(1)==base['y']
    report['components'][str(k)]={'raw_accuracy':metrics(out['z'],out['y'])['accuracy'],'mean_delta':mean_delta.tolist(),'centered_accuracy':metrics(centered['z'],centered['y'])['accuracy'],'centered_paired':paired(base,centered),'rescued_by_class':torch.bincount(base['y'][~old_ok&new_ok],minlength=10).tolist(),'regressed_by_class':torch.bincount(base['y'][old_ok&~new_ok],minlength=10).tolist()}
interaction=raw_both['z']-outputs[1]['z']-outputs[6]['z']+base['z'];interaction-=interaction.mean(0)
report['interaction_centered_logit_rms']=interaction.square().mean(0).sqrt().tolist()
report['both_centered_paired']=paired(base,both)
write('diagnostics/i69-opposite-edge-factorial.json',report);print('OPPOSITE_EDGE_FACTORIAL',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i69-opposite-edge-factorial-centering','source':__file__,'source_hash':sha(__file__),'inputs':{**{n:sha('diagnostics/'+n+'.pt') for n in ['i59-centered-parity-development','i68-paired-edge-reference-development','i68-paired-edge-development','i69-edge-1-only','i69-edge-6-only']},'projected_feature_cache':sha('cache/i68-paired-edge-development.pt')},'new_model_evaluations':0,'cached_score_operations':'Two unconditional per-component mean-logit subtractions for descriptive causal comparisons and one factorial logit interaction. Model intervention forwards are separately recorded in main ledger. No selection or coefficient fit.'});write(p,rows)
it.finish(it.base,'Predeclared first-layer1/6 factorial interventions dissect the rejected68 projection. Existing current59 remains incumbent; diagnostic centered scores cannot be selected as a checkpoint.')
r=read('research-state.json');r.update(iteration=69,next_iteration=70,incumbent='iter-69.pt',incumbent_hash=sha('iter-69.pt'),updated_unix=time.time(),next='Inspect69 per-edge causal dissection and interaction before deciding whether any further mechanism is justified. Counterfactual centered scores are diagnostics only; no selection occurred. Current59 caches remain valid. Do not tune projection mixing strength.');write('research-state.json',r)
