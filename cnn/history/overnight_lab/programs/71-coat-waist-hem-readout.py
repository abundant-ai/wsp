from lab import *
it=Iteration(71,__file__)
base_dev=cached('i59-centered-parity-development');b=base_dev['b'][:,14];mean_flare=(b[:,4,0]+b[:,4,4]-b[:,2,0]-b[:,2,4]).mean()
compact=Path('diagnostics/replay-inputs/i71-mean-flare.pt');assert not compact.exists();torch.save({'mean_flare':mean_flare},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'base_cache_hash':sha('cache/i59-centered-parity-development.pt'),'derivation':'Unconditional exact mean of the predeclared70b four-cell lower-minus-waist lateral B14 contrast; no labels or fitted coefficient.'})
def coat_waist_contrast(s):
    h=s['head.weight'].view(10,16,5,5)
    h[4,14,2,0]+=.25;h[4,14,2,4]+=.25
    h[4,14,4,0]-=.25;h[4,14,4,4]-=.25
    s['head.bias'][4]+=.25*mean_flare
p=it.edit('centered-coat-waist-hem-contrast',coat_waist_contrast,reason='70b top/dress contrast reinforces errors, so no top/dress edit. 70c fixed waist-versus-lower lateral occupancy separates missedcoats from reverse errors: development coat-as-dress flare-1.188 vs dress-as-coat-.261; coat-as-shirt-.173 vs shirt-as-coat+.027; coat/pullover groups nearly overlap. Test one coat-only readout equal to quarter of waist-minus-lower contrast, a signed four-cell average. Fixed unit-average scale, no coefficient/region search. Preserve unconditional development coat-logit mean exactly with head-bias compensation, using no labels. Other class readouts and current pocket remain unchanged.')
ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='coat-waist-hem-practice',split='all',cache='i59-centered-parity-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='coat-waist-hem-development',ids=torch.arange(50000),cache='i59-centered-parity-development',keep=True)
print('DEVELOPMENT_PAIRED',paired(base_dev,dev));print('MEAN_COAT_LOGIT_ERROR',float((dev['z'][:,4].mean()-base_dev['z'][:,4].mean()).abs()))
report={}
for name,a,z in [('practice',ref,out),('development',base_dev,dev)]:
    old=a['z'].argmax(1);new=z['z'].argmax(1);y=a['y'];resc=(old!=y)&(new==y);reg=(old==y)&(new!=y)
    report[name]={'rescued_by_class':torch.bincount(y[resc],minlength=10).tolist(),'regressed_by_class':torch.bincount(y[reg],minlength=10).tolist(),'rescued_ids':a['ids'][resc].tolist(),'regressed_ids':a['ids'][reg].tolist()}
write('diagnostics/i71-coat-waist-hem-changes.json',report);print('CHANGED_CLASSES',json.dumps({k:{a:b for a,b in v.items() if not a.endswith('_ids')} for k,v in report.items()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base_dev['z'],base_dev['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One centered quarter-scale waist-minus-hem lateral contrast for coat only. Confirmation{baseacc:.4f}->{editacc:.4f};development{devbase:.4f}->{devedit:.4f}. No coefficient sweep, first-layer or capacity change.')
r=read('research-state.json');r.update(iteration=71,next_iteration=72,incumbent='iter-71.pt',incumbent_hash=sha('iter-71.pt'),updated_unix=time.time(),next='Inspect71 centered coat waist-to-hem readout and affected class boundaries. Do not sweep gain. If accepted, use71 current caches/diagnostics; if rejected retain59. Potential separate hypothesis: current pocket uses absolute contrast threshold; a relative-brightness stencil might retain dark neck evidence, but requires causal synthetic/natural diagnosis before any readout.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Mean-preserving coat readout adds quarter of B14 waist-minus-hem lateral contrast71.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i71-coat-waist-hem-practice','development_diagnostic':'i71-coat-waist-hem-development','full_current_development_cache':'i71-coat-waist-hem-development','compatible_a_cache':'i59-centered-parity-development'},uncertainty='Adaptively selected fixed anatomical readout. Confirmation/development are reused; final/reference evaluation remains sealed.')
else:r['recent_negative_results'].append(f'71 centered coat waist-hem readout: confirmation{editacc:.4f},development{devedit:.4f}; rejected.')
write('research-state.json',r)
