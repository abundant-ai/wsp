from lab import *
it=Iteration(59,__file__)
base_dev=diag('i36-pocket-top-development');parity_dev=diag('i58-diagonal-parity-development');mean_logit_delta=(parity_dev['z']-base_dev['z']).mean(0)
compact=Path('diagnostics/replay-inputs/i59-mean-logit-delta.pt');assert not compact.exists()
torch.save({'mean_logit_delta':mean_logit_delta},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'original_diagnostic_hash':sha('diagnostics/i36-pocket-top-development.pt'),'parity_diagnostic_hash':sha('diagnostics/i58-diagonal-parity-development.pt'),'derivation':'Exact unconditional CPU mean of observed parity-minus-selected development logits; no labels used, fitting or tunable coefficient.'})
def preserve_mean_logits(s):
    s['head.bias']-=mean_logit_delta
p=it.edit('mean-preserving-diagonal-parity',preserve_mean_logits,base='i58-diagonal-gap-parity.pt',reason='Parity58 reduces mean A5 activity by7.7% and shifts mean logits nonuniformly: bag+0.136,boot+0.092,sandal-0.067. Pre-activation mean correction would not restore pooling-induced output shifts. Restore exact unconditional mean output logits through one head-bias subtraction of the observed development mean difference, isolating centered spatial-response changes. This is a fixed moment-preservation constraint, not label-conditioned calibration, regression, a fitted gain or a normalization sweep.')
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm');out=it.probe(p,tag='centered-parity-practice',split='all',cache='i58-diagonal-parity-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='centered-parity-development',ids=torch.arange(50000),cache='i58-diagonal-parity-development',keep=True)
print('DEVELOPMENT_PAIRED',paired(base_dev,dev));print('MEAN_LOGIT_MAX_ERROR',float((dev['z'].mean(0)-base_dev['z'].mean(0)).abs().max()))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base_dev['z'],base_dev['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Diagonal parity with exact unconditional mean-logit preservation. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. New first-layer caches58 used; no fit or normalization sweep.')
r=read('research-state.json');r.update(iteration=59,next_iteration=60,incumbent='iter-59.pt',incumbent_hash=sha('iter-59.pt'),updated_unix=time.time(),next='Inspect59 mean-preserving parity result. This is the one moment-preservation control; do not sweep gain or normalization layer. If rejected, close parity mechanism. Formula audit needs i59 compact mean_logit_delta binding. If selected, first-layer5 changed and initial A caches remain invalid.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' First-layer diagonal-gap5 averaged with180-degree rotation; original mean development logits restored by subtracting the unconditional parity-minus-selected logit mean from head biases.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i59-centered-parity-practice','development_diagnostic':'i59-centered-parity-development','full_current_development_cache':'i59-centered-parity-development','compatible_a_cache':'i59-centered-parity-development'},conv1_unchanged=False)
else:r['recent_negative_results'].append(f'59 mean-preserving parity: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
