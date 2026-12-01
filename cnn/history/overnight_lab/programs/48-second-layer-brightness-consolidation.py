from lab import *

it=Iteration(48,__file__)
mean_b=cached('i02-development-baseline')['b'].mean(0)
compact=Path('diagnostics/replay-inputs/i48-mean-b.pt')
if compact.exists():raise ValueError('Immutable derived input exists')
torch.save({'mean_b':mean_b},compact)
write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'original_cache_hash':sha('cache/i02-development-baseline.pt'),'derivation':'Exact unconditional initial development b.mean(0). Only unchanged channels3/14 enter the formula; no labels or fitting.'})
def consolidate_second_brightness(s):
    dc=s['conv1.weight'].sum((1,2,3));b1=s['conv1.bias'];active=(dc*.5+b1)>0
    sums=s['conv2.weight'].sum((2,3));alpha=sums@(dc*active);beta=sums@(b1*active)+s['conv2.bias']
    assert alpha[14]>0 and alpha[3]>0 and alpha[3]*.5+beta[3]>0 and alpha[14]*.5+beta[14]>0
    ratio=alpha[3]/alpha[14]
    h=s['head.weight'].view(10,16,5,5);old=h[:,3].clone()
    h[:,14]+=ratio*old;h[:,3].zero_()
    s['head.bias']+=(old*(mean_b[3]-ratio*mean_b[14])).sum((1,2))
p=it.edit('second-brightness-consolidation',consolidate_second_brightness,reason='Unlabeled development B3/B14 correlation0.988740 motivates one affine consolidation. Scale is the ratio of exact uniform-intensity0.5 active-branch slopes calculated from existing kernels, not an activation regression. Move H3 into H14 with this scale and restore unconditional mean logits using meanB3-ratio*meanB14. Head channel3 becomes unused; conv1/conv2 and the selected pocket channel4 are unchanged. No pair or coefficient sweep.')
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm')
out=it.probe(p,tag='second-brightness-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='second-brightness-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
print('MEAN_LOGIT_PRESERVATION_MAX',float((dev['z'].mean(0)-base['z'].mean(0)).abs().max()))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One mean-preserving second-layer brightness consolidation. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Natural feedback tests whether high feature correlation permits capacity reuse; no regression or pair sweep.')
r=read('research-state.json');r.update(iteration=48,next_iteration=49,incumbent='iter-48.pt',incumbent_hash=sha('iter-48.pt'),updated_unix=time.time(),next='Inspect second-layer consolidation cost and whether mean logits were preserved. If its cost is low, unused B3 can host an independently justified feature while retaining pocket B4. If large, do not infer redundancy merely from correlation.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Added second-layer B3->B14 head consolidation with weight-derived slope ratio and unconditional mean-logit bias correction; head B3 is now unused.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i48-second-brightness-practice','development_diagnostic':'i48-second-brightness-development','compatible_initial_a_cache':'i02-development-baseline'})
write('research-state.json',r)
