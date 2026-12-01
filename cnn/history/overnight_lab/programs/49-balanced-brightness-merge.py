from lab import *

it=Iteration(49,__file__)
def balanced_kernel(s):
    dc=s['conv1.weight'].sum((1,2,3));active=(dc*.5+s['conv1.bias'])>0
    alpha=s['conv2.weight'].sum((2,3))@(dc*active);ratio=alpha[3]/alpha[14]
    s['conv2.weight'][14]=.5*(s['conv2.weight'][14]+s['conv2.weight'][3]/ratio)
    s['conv2.bias'][14]=.5*(s['conv2.bias'][14]+s['conv2.bias'][3]/ratio)
k=it.edit('balanced-brightness-kernel',balanced_kernel,reason='Unilateral B3->B14 consolidation lost confirmation accuracy. A fixed equal mixture of B14 and B3/ratio has much smaller ideal discarded readout error (development0.02148 vs0.04940 RMS). Construct the corresponding average kernel and bias first, and measure real pooled activations before the final head merge. Equal weighting is the symmetric algebraic construction; no mixture-strength sweep.')
s=state(it.base);dc=s['conv1.weight'].sum((1,2,3));active=(dc*.5+s['conv1.bias'])>0
alpha=s['conv2.weight'].sum((2,3))@(dc*active);ratio=alpha[3]/alpha[14]
initial=cached('i02-development-baseline');mean_old=initial['b'].mean(0)
it.use_data('development.pt');filtered=it.probe(k,tag='balanced-kernel-development',ids=torch.arange(50000),cache='i02-development-baseline',keep=True)
mean_new=filtered['b'].mean(0)
gap=filtered['b'][:,14]-.5*(initial['b'][:,14]+initial['b'][:,3]/ratio)
print('POOLING_AVERAGE_GAP',json.dumps({'mean':float(gap.mean()),'rms':float(gap.square().mean().sqrt()),'min':float(gap.min()),'max':float(gap.max()),'ratio':float(ratio)}))
compact=Path('diagnostics/replay-inputs/i49-merge-inputs.pt')
if compact.exists():raise ValueError('Immutable derived input exists')
torch.save({'mean_old':mean_old,'mean_new':mean_new,'ratio':ratio},compact)
write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'original_cache_hash':sha('cache/i02-development-baseline.pt'),'new_cache_hash':sha('cache/i49-balanced-kernel-development.pt'),'derivation':'Unconditional old/new development feature means and weight-derived original uniform-field slope ratio. No labels, regression or fitting.'})
def balanced_readout(s):
    h=s['head.weight'].view(10,16,5,5);old3=h[:,3].clone();old14=h[:,14].clone()
    merged=old14+ratio*old3
    h[:,14]=merged;h[:,3].zero_()
    s['head.bias']+=(old3*mean_old[3]+old14*mean_old[14]-merged*mean_new[14]).sum((1,2))
p=it.edit('balanced-brightness-consolidation',balanced_readout,base=k,reason='Complete the fixed equal-mixture construction: H14 becomes H14+ratio*H3 and H3 is zeroed. Preserve unconditional mean logits using the measured averaged-kernel B14 mean, including actual ReLU/max-pooling effects. Other feature channels, including selected pocket4, remain unchanged.')
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm')
it.use_data('practice.pt');out=it.probe(p,tag='balanced-merge-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='balanced-merge-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
print('MEAN_LOGIT_PRESERVATION_MAX',float((dev['z'].mean(0)-base['z'].mean(0)).abs().max()));print('ACTUAL_LOGIT_ERROR_RMS',float((dev['z']-base['z']).square().mean().sqrt()))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Fixed balanced brightness-kernel/readout merge. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Averaged-kernel pooling gap and exact mean-logit restoration measured; no mixture-strength sweep.')
r=read('research-state.json');r.update(iteration=49,next_iteration=50,incumbent='iter-49.pt',incumbent_hash=sha('iter-49.pt'),updated_unix=time.time(),next='Inspect balanced merge accuracy and pooling gap. If useful capacity is freed, B3 can be repurposed while pocket4 remains. No additional mixture-strength or pair search.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Added equal-mixture B3/B14 brightness kernel retained in14, merged head14 and zero head3, with unconditional mean-logit bias restoration. B3 is unused.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i49-balanced-merge-practice','development_diagnostic':'i49-balanced-merge-development','compatible_initial_a_cache':'i02-development-baseline'})
write('research-state.json',r)
