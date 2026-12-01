from lab import *
it=Iteration(63,__file__)
def zero_diagonal_bias(s):
    s['conv1.bias'][5]=0.
raw=it.edit('zero-bias-diagonal-gap',zero_diagonal_bias,reason='Calibration-only intermediate, not eligible for selection. Selected diagonal-gap5 has negative bias-0.07269; exact dimming control62 shows thresholding removes responses beyond proportional contrast scaling. Set this single bias to0 to impose positive homogeneity on that filter while preserving its half-turn-even kernel. A final unconditional mean-logit correction is predeclared before observing this intermediate; no threshold/gain sweep.')
it.use_data('development.pt');raw_dev=it.probe(raw,tag='zero-bias-reference-development',ids=torch.arange(50000))
base_dev=diag('i59-centered-parity-development');mean_logit_delta=(raw_dev['z']-base_dev['z']).mean(0)
compact=Path('diagnostics/replay-inputs/i63-mean-logit-delta.pt');assert not compact.exists()
torch.save({'mean_logit_delta':mean_logit_delta},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'base_diagnostic_hash':sha('diagnostics/i59-centered-parity-development.pt'),'raw_diagnostic_hash':sha('diagnostics/i63-zero-bias-reference-development.pt'),'derivation':'Exact unconditional mean(raw zero-bias development logits minus selected59 logits); labels unused, no fitted coefficient.'})
def preserve_output_means(s):
    s['head.bias']-=mean_logit_delta
p=it.edit('mean-preserving-homogeneous-diagonal-gap',preserve_output_means,base=raw,reason='Predeclared final stage of zero-bias homogeneity test: subtract exact unconditional development mean-logit shift. This restores current class-score means and isolates contrast-dependent feature changes. Only this centered candidate is eligible for natural selection; raw intermediate cannot be selected. No label-conditioned calibration, optimizer, threshold search or gain sweep.')
it.use_data('practice.pt');ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='homogeneous-gap-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='homogeneous-gap-development',ids=torch.arange(50000),keep=True)
print('DEVELOPMENT_PAIRED',paired(base_dev,dev));print('MEAN_LOGIT_MAX_ERROR',float((dev['z'].mean(0)-base_dev['z'].mean(0)).abs().max()))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base_dev['z'],base_dev['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One zero-bias diagonal-gap filter with predeclared mean-logit preservation. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. Raw intermediate not eligible; all probes use new full first-layer execution, no stale A cache.')
r=read('research-state.json');r.update(iteration=63,next_iteration=64,incumbent='iter-63.pt',incumbent_hash=sha('iter-63.pt'),updated_unix=time.time(),next='Inspect63 zero-bias homogeneity test. Only centered candidate was eligible; do not select raw intermediate or sweep threshold. If selected, new first bias invalidates58/59 A caches and current caches are i63-homogeneous-gap-*. If rejected, current59 caches remain valid. Formula audit needs63 mean_logit_delta binding.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' First-layer5 bias set to0 for positive homogeneity; current mean logits restored by unconditional head-bias compensation63.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i63-homogeneous-gap-practice','development_diagnostic':'i63-homogeneous-gap-development','full_current_development_cache':'i63-homogeneous-gap-development','compatible_a_cache':'i63-homogeneous-gap-development'},conv1_unchanged=False)
else:r['recent_negative_results'].append(f'63 centered zero-bias diagonal gap: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
