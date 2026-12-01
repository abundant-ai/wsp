from lab import *
it=Iteration(74,__file__)
s=state(it.base);dc=float(s['conv1.weight'][3].sum());cap=.5*dc+float(s['conv1.bias'][3]);assert cap>0
# A bounded monotone brightness response can be represented by two ReLU
# filters, but the present network has no spare first-layer filter. These are
# causal controls only; any later weight realization must pay its capacity cost.
def clip_brightness(a):
    a=a.clone();a[:,3]=a[:,3].clamp_max(cap);return a
def half_brightness(a):
    a=a.clone();a[:,3]*=.5;return a
refs={'development':diag('i59-centered-parity-development'),'practice':diag('i59-centered-parity-practice')};means={};report={'scope':'Two predeclared causal controls: midpoint saturation of existing brightness3 versus halving its gain. No cap/gain search, no candidate edit or selection. Unconditional development output means are restored descriptively for each intervention to separate feature changes from global offsets. Exact saturation would require another first-layer ReLU channel; current slots are occupied.','cap':cap,'controls':{}}
for name,fn in [('midpoint_clip',clip_brightness),('half_gain',half_brightness)]:
    it.use_data('development.pt');out=it.probe(tag=name+'-development',ids=torch.arange(50000),cache='i59-centered-parity-development',intervention=('a',fn))
    ref=refs['development'];mean_delta=(out['z']-ref['z']).mean(0);means[name]=mean_delta;centered={**out,'z':out['z']-mean_delta};oldok=ref['z'].argmax(1)==ref['y'];newok=centered['z'].argmax(1)==ref['y'];y=ref['y']
    report['controls'][name]={'mean_logit_delta':mean_delta.tolist(),'development_raw_accuracy':metrics(out['z'],y)['accuracy'],'development_centered_accuracy':metrics(centered['z'],y)['accuracy'],'development_centered_paired':paired(ref,centered),'rescued_by_class':torch.bincount(y[~oldok&newok],minlength=10).tolist(),'regressed_by_class':torch.bincount(y[oldok&~newok],minlength=10).tolist()}
    it.use_data('practice.pt');out=it.probe(tag=name+'-practice',split='all',cache='i59-centered-parity-practice',intervention=('a',fn));ref=refs['practice'];centered={**out,'z':out['z']-mean_delta};ix=split_ids('confirm')
    report['controls'][name].update(practice_raw_accuracy=metrics(out['z'],out['y'])['accuracy'],practice_centered_accuracy=metrics(centered['z'],out['y'])['accuracy'],confirmation_centered_accuracy=metrics(centered['z'][ix],out['y'][ix])['accuracy'],practice_centered_paired=paired(ref,centered))
write('diagnostics/i74-brightness-saturation-controls.json',report);print('BRIGHTNESS_SATURATION_CONTROLS',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i74-brightness-control-centering','source':__file__,'source_hash':sha(__file__),'inputs':{**{n:sha('diagnostics/'+n+'.pt') for n in ['i59-centered-parity-development','i59-centered-parity-practice','i74-midpoint_clip-development','i74-midpoint_clip-practice','i74-half_gain-development','i74-half_gain-practice']},'checkpoint':sha(it.base)},'new_model_evaluations':0,'cached_score_operations':'Predeclared unconditional development-mean logit correction for two separately ledger-logged causal interventions, applied unchanged to practice. No weight realization, cap/gain search, or candidate selection.'});write(p,rows)
it.finish(it.base,'Fixed brightness3 saturation and half-gain causal controls, with separate recorded mean correction. No candidate selection; any realizable saturation must pay for a first-layer channel and pass natural selection anew.')
r=read('research-state.json');r.update(iteration=74,next_iteration=75,incumbent='iter-74.pt',incumbent_hash=sha('iter-74.pt'),updated_unix=time.time(),next='Inspect74 brightness saturation versus gain-control evidence. These interventions are not realizable current checkpoints and cannot be selected. Exact saturating brightness requires a second ReLU channel, so any continuation must explicitly account for earlier brightness2 consolidation cost37. Do not sweep caps or gains; current selected59 remains.');write('research-state.json',r)
