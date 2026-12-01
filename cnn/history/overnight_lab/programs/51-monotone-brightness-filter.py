from lab import *

it=Iteration(51,__file__)
def positive_brightness(s):
    old=s['conv1.weight'][3].clone();dc=old.sum();positive=old.clamp_min(0)
    assert dc>0 and positive.sum()>0
    s['conv1.weight'][3]=positive*(dc/positive.sum())
p=it.edit('monotone-brightness-filter',positive_brightness,reason='The dominant first-layer brightness filter3 has one negative bottom-right tap despite broad positive spatial averaging. Project this one physically brightness-like filter to nonnegative weights and rescale to preserve its exact total DC gain; retain its bias. This enforces monotonic response to pixel intensity before ReLU/max pooling, without a strength sweep, learned coefficient fit, or changing other filters. The learned negative tap may be useful, so natural acceptance must decide.')
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm')
out=it.probe(p,tag='monotone-brightness-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
old=state(it.base);new=state(p)
print('BRIGHTNESS_FILTER_CHANGE',json.dumps({'old_dc':float(old['conv1.weight'][3].sum()),'new_dc':float(new['conv1.weight'][3].sum()),'old_min':float(old['conv1.weight'][3].min()),'new_min':float(new['conv1.weight'][3].min()),'a3_mean_change':float((out['a'][:,3]-ref['a'][:,3]).mean()),'a3_rms_change':float((out['a'][:,3]-ref['a'][:,3]).square().mean().sqrt()),'other_first_channels_max_change':float((out['a'][:,[0,1,2,4,5,6,7]]-ref['a'][:,[0,1,2,4,5,6,7]]).abs().max())}))
it.use_data('development.pt');dev=it.probe(p,tag='monotone-brightness-development',ids=torch.arange(50000),keep=True)
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Nonnegative projection of one brightness-like first-layer filter with preserved DC gain. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. No activation cache from the old first layer was used for model execution.')
r=read('research-state.json');r.update(iteration=51,next_iteration=52,incumbent='iter-51.pt',incumbent_hash=sha('iter-51.pt'),updated_unix=time.time(),next='Inspect monotone-brightness filter results and changed examples. A constant-field-preserving physical prior is not automatically useful; do not sweep projection strengths. If selected, initial A caches are invalid and current caches are i51-monotone-brightness-practice/development.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' First-layer brightness filter3 projected to nonnegative coefficients with original DC gain preserved; bias unchanged.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i51-monotone-brightness-practice','development_diagnostic':'i51-monotone-brightness-development','compatible_a_cache':'i51-monotone-brightness-development'},conv1_unchanged=False)
write('research-state.json',r)
