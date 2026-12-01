from lab import *
it=Iteration(80,__file__)
def zero_dc_diagonal_filter(s):
    w=s['conv1.weight'][5,0];w-=w.mean()
    assert abs(float(w.sum()))<1e-6 and torch.equal(w,w.flip((0,1)))
raw=it.edit('zero-dc-diagonal-detail',zero_dc_diagonal_filter,reason='Calibration-only intermediate, ineligible for selection. Current half-turn-even diagonal filter5 still has positive DC, so bright uniform fields activate it above its negative bias. Footwear texture diagnostics76c/d showed brightness-density confounding rather than a clean orientation cue. Test a pure fixed bandpass projection: subtract the kernel mean, preserving every nonconstant kernel component and the accepted half-turn symmetry; retain the original bias and all other filters. No threshold/gain search or channel sweep. This may remove useful learned brightness evidence, so only a predeclared unconditional mean-logit-preserved candidate is eligible.')
it.use_data('development.pt');raw_dev=it.probe(raw,tag='zero-dc-reference-development',ids=torch.arange(50000))
base_dev=diag('i59-centered-parity-development');mean_logit_delta=(raw_dev['z']-base_dev['z']).mean(0)
compact=Path('diagnostics/replay-inputs/i80-mean-logit-delta.pt');assert not compact.exists()
torch.save({'mean_logit_delta':mean_logit_delta},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'base_diagnostic_hash':sha('diagnostics/i59-centered-parity-development.pt'),'raw_diagnostic_hash':sha('diagnostics/i80-zero-dc-reference-development.pt'),'derivation':'Exact unconditional mean(raw zero-DC development logits minus selected59 logits); labels unused, no fitted coefficient.'})
def preserve_output_means(s):
    s['head.bias']-=mean_logit_delta
p=it.edit('mean-preserving-zero-dc-diagonal-detail',preserve_output_means,base=raw,reason='Predeclared final stage of zero-DC diagonal-detail test: subtract exact unconditional development mean-logit shift. This restores current class-score means and isolates bandpass feature changes. Only this centered candidate is eligible for natural selection; raw intermediate cannot be selected. No label-conditioned calibration, optimizer, threshold search or gain sweep.')
it.use_data('practice.pt');ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='zero-dc-detail-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='zero-dc-detail-development',ids=torch.arange(50000),keep=True)
print('DEVELOPMENT_PAIRED',paired(base_dev,dev));print('MEAN_LOGIT_MAX_ERROR',float((dev['z'].mean(0)-base_dev['z'].mean(0)).abs().max()))
x=torch.zeros(4,1,28,28);x[1]=.5;x[2]=1.;yy,xx=torch.meshgrid(torch.arange(28),torch.arange(28),indexing='ij');x[3,0]=((yy+xx)%2).float()*.8
controls={}
for label,checkpoint in [('old',it.base),('zero_dc',p)]:
    it.use_data('practice.pt');o=it.probe(checkpoint,tag=label+'-uniform-controls',ids=torch.arange(4),transform=lambda _:x.cuda(),keep=True)
    controls[label]={'first5_peak':o['a'][:,5].flatten(1).max(1).values.tolist(),'first5_mean':o['a'][:,5].mean((1,2)).tolist()}
assert max(controls['zero_dc']['first5_peak'][:3])==0.
write('diagnostics/i80-zero-dc-controls.json',controls);print('ZERO_DC_CONTROLS',json.dumps(controls))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base_dev['z'],base_dev['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One zero-DC diagonal-detail projection with predeclared mean-logit preservation. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. Raw intermediate not eligible; all probes use new full first-layer execution, no stale A cache.')
r=read('research-state.json');r.update(iteration=80,next_iteration=81,incumbent='iter-80.pt',incumbent_hash=sha('iter-80.pt'),updated_unix=time.time(),next='Inspect80 zero-DC diagonal-detail projection. Only centered candidate was eligible; do not select raw intermediate or sweep residual DC or threshold. If selected, new first-layer5 kernel invalidates58/59 A caches and current caches are i80-zero-dc-detail-*. If rejected, current59 caches remain valid. Formula audit needs80 mean_logit_delta binding.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' First-layer5 kernel mean removed for zero DC, retaining its negative bias and half-turn symmetry; current mean logits restored by unconditional head-bias compensation80.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i80-zero-dc-detail-practice','development_diagnostic':'i80-zero-dc-detail-development','full_current_development_cache':'i80-zero-dc-detail-development','compatible_a_cache':'i80-zero-dc-detail-development'},conv1_unchanged=False)
    r.pop('descriptive_paired_uncertainty',None)
    r['uncertainty']='Adaptively selected zero-DC projection on reused editor data; no independent generalization claim. Final/reference evaluation sealed.'
else:r['recent_negative_results'].append(f'80 centered zero-DC diagonal detail: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
