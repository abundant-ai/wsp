from lab import *
it=Iteration(73,__file__)
def original_top_readout(s):
    s['head.weight'].view(10,16,5,5)[0,4,1,2]=2.
raw=it.edit('relative-neck-original-readout',original_top_readout,base='i72-disconnected-relative-neck-contrast.pt',reason='Calibration-only intermediate, ineligible for selection. Relative contrast72 retains dark notches and rejects uniform/filled bodies, but also responds to vertical slits. Natural top/shirt mean response separates modestly; top/dress direction remains adverse. Test exactly the existing selected pocket readout2 at row1,col2, with no threshold/gain/location change. Unconditional development mean-logit preservation is predeclared to distinguish changed feature information from a global top offset. No raw intermediate selection.')
it.use_data('development.pt');raw_dev=it.probe(raw,tag='relative-neck-reference-development',ids=torch.arange(50000),cache='i59-centered-parity-development')
base_dev=diag('i59-centered-parity-development');mean_logit_delta=(raw_dev['z']-base_dev['z']).mean(0)
compact=Path('diagnostics/replay-inputs/i73-mean-logit-delta.pt');assert not compact.exists()
torch.save({'mean_logit_delta':mean_logit_delta},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'base_diagnostic_hash':sha('diagnostics/i59-centered-parity-development.pt'),'raw_diagnostic_hash':sha('diagnostics/i73-relative-neck-reference-development.pt'),'derivation':'Exact unconditional mean(raw relative-neck development logits minus selected59 logits); labels unused, no fitted coefficient.'})
def preserve_output_means(s):
    s['head.bias']-=mean_logit_delta
p=it.edit('mean-preserving-relative-neck',preserve_output_means,base=raw,reason='Predeclared final stage of relative neck-contrast test: subtract exact unconditional development mean-logit shift. This restores current class-score means and isolates relative neck-feature changes. Only this centered candidate is eligible for natural selection; raw intermediate cannot be selected. No label-conditioned calibration, optimizer, threshold search or gain sweep.')
it.use_data('practice.pt');ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='relative-neck-practice',split='all',cache='i59-centered-parity-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='relative-neck-development',ids=torch.arange(50000),cache='i59-centered-parity-development',keep=True)
print('DEVELOPMENT_PAIRED',paired(base_dev,dev));print('MEAN_LOGIT_MAX_ERROR',float((dev['z'].mean(0)-base_dev['z'].mean(0)).abs().max()))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base_dev['z'],base_dev['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One relative neck-contrast feature with predeclared mean-logit preservation. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. Raw intermediate not eligible; all probes use compatible59 first-layer activation caches.')
r=read('research-state.json');r.update(iteration=73,next_iteration=74,incumbent='iter-73.pt',incumbent_hash=sha('iter-73.pt'),updated_unix=time.time(),next='Inspect73 relative neck-contrast test. Only centered candidate was eligible; do not select raw intermediate or sweep threshold or gain. If selected, firstlayer A stays compatible with59 but current B/Z caches are i73-relative-neck-*. If rejected, current59 caches remain valid. Formula audit needs73 mean_logit_delta binding.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Pocket channel4 uses90percent surround-minus-center relative brightness contrast instead of an absolute0.1 threshold; current mean logits restored by unconditional head-bias compensation73.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i73-relative-neck-practice','development_diagnostic':'i73-relative-neck-development','full_current_development_cache':'i73-relative-neck-development','compatible_a_cache':'i73-relative-neck-development'},conv1_unchanged=False)
    r['uncertainty']='Adaptively selected relative-contrast feature; reused natural confirmation/development, final evaluation remains sealed.'
else:r['recent_negative_results'].append(f'73 centered relative neck-contrast: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
