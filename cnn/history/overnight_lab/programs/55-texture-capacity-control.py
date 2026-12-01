from lab import *
it=Iteration(55,__file__)
mean_a=cached('i02-development-baseline')['a'].mean(0)
compact=Path('diagnostics/replay-inputs/i55-mean-a.pt');assert not compact.exists()
torch.save({'mean_a':mean_a},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'original_cache_hash':sha('cache/i02-development-baseline.pt'),'derivation':'Exact unconditional initial development a.mean(0); no labels or fitting.'})
def disconnect_texture(s):
    old=s['conv2.weight'][:,5].clone()
    contribution=F.conv2d(mean_a[None,5:6],old[:,None]).mean((0,2,3))
    s['conv2.bias']+=contribution
    s['conv2.weight'][:,5].zero_()
p=it.edit('mean-preserving-texture-disconnection',disconnect_texture,reason='First-layer5 is a strongly anisotropic high-frequency filter with the smallest mean pooled response0.07666, versus0.19961 or greater for every other channel. Its downstream weights are substantial, so low activation does not establish dispensability. Measure one explicit capacity control: remove its conv2 consumers and add their exact unconditional mean preactivation to conv2 biases. No data fit, head adjustment, channel sweep or claim that activation magnitude proves importance. If expensive, retain the learned texture path; if inexpensive, later reuse must still pay its measured cost.')
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm');out=it.probe(p,tag='texture-disconnect-practice',split='all',cache='i36-pocket-top-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='texture-disconnect-development',ids=torch.arange(50000),cache='i02-development-baseline',keep=True)
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
y=dev['y'];old=base['z'].argmax(1);new=dev['z'].argmax(1);print('DEVELOPMENT_CLASS_CHANGES',json.dumps({'rescues':torch.bincount(y[(old!=y)&(new==y)],minlength=10).tolist(),'regressions':torch.bincount(y[(old==y)&(new!=y)],minlength=10).tolist()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Mean-preserving removal of first-layer texture5 consumers. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. Low amplitude was only motivation for a causal capacity control.')
r=read('research-state.json');r.update(iteration=55,next_iteration=56,incumbent='iter-55.pt',incumbent_hash=sha('iter-55.pt'),updated_unix=time.time(),next='Inspect55 texture-channel capacity cost. Do not infer expendability from activation magnitude or sweep other channels. If natural loss is large, preserve texture5 and move to another mechanism. If small, a bounded-dark feature could use freed5 but must retain full branch costs. Formula audit needs55 compact mean_a support.')
r['recent_negative_results'].append('54 height contrast fails natural-error test: original heel regressions have stronger lower-minus-upper response than rescues; all9 bounded branch regressions have zero upper response. No readout edit. Empty quantile group fixed in immutable54b using saved54 probe, without repeated forwards.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' First-layer texture5 consumers removed with mean-preactivation-preserving conv2 bias compensation.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i55-texture-disconnect-practice','development_diagnostic':'i55-texture-disconnect-development','full_current_development_cache':'i55-texture-disconnect-development','compatible_initial_a_cache':'i02-development-baseline'})
else:r['recent_negative_results'].append(f'55 texture5 disconnection: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
