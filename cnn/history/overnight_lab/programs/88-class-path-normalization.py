from lab import *
it=Iteration(88,__file__)
base=state(it.base)
def bounds_only(s):
    h=s['head.weight'].view(10,16,5,5);hc=h-h.mean(0,keepdim=True);g1=s['conv1.weight'].abs().sum((1,2,3));g2=(s['conv2.weight'].abs().sum((2,3))*g1[None,:]).sum(1)
    return (hc.abs()*g2[None,:,None,None]).sum((1,2,3))
original_bounds=bounds_only(base);rescaled={k:v.clone() for k,v in base.items()}
rescaled['conv1.weight'][3]*=2;rescaled['conv1.bias'][3]*=2;rescaled['conv2.weight'][:,3]/=2
rescaled['conv2.weight'][14]*=2;rescaled['conv2.bias'][14]*=2;rescaled['head.weight'].view(10,16,5,5)[:,14]/=2
rescaled_bounds=bounds_only(rescaled);invariance_error=float((rescaled_bounds-original_bounds).abs().max());assert torch.allclose(rescaled_bounds,original_bounds,atol=1e-4,rtol=1e-6)
# These tensor copies only verify a parameterization identity; no forward,
# candidate, accuracy, fitting or search is performed on them.
proof={'original_bounds':original_bounds.tolist(),'fixed_scales':(original_bounds.mean()/original_bounds).tolist(),'positive_hidden_rescaling_bound_max_error':invariance_error,'scope':'Algebra-only validation with fixedfactor2 on first-layer3 and second-layer14 plus inverse downstream compensation. No model execution or checkpoint saved for the validation copy. Bounds refer to original class-minus-common-head directions; final pairwise sensitivities are not asserted equal.'};write('diagnostics/i88-path-normalization-algebra.json',proof);print('PATH_NORMALIZATION_ALGEBRA',json.dumps(proof))
dev_ref=cached('i84-centered-forefoot-development');mean_b=dev_ref['b'].mean(0).flatten();compact=Path('diagnostics/replay-inputs/i88-mean-b.pt');assert not compact.exists();torch.save({'mean_b':mean_b},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'base_cache_hash':sha('cache/i84-centered-forefoot-development.pt'),'derivation':'Exact unconditional mean current84 development pooled B, flattened. Labels unused. Used only to preserve existing mean logits under parameter-derived head normalization.'})
def normalize_class_paths(s):
    old=s['head.weight'].view(10,16,5,5).clone();common=old.mean(0,keepdim=True);contrast=old-common
    g1=s['conv1.weight'].abs().sum((1,2,3));g2=(s['conv2.weight'].abs().sum((2,3))*g1[None,:]).sum(1)
    bound=(contrast.abs()*g2[None,:,None,None]).sum((1,2,3));assert (bound>0).all()
    alpha=bound.mean()/bound;new=common+alpha[:,None,None,None]*contrast
    s['head.weight']=new.flatten(1);s['head.bias']+=((old-new).flatten(1)*mean_b[None,:]).sum(1)
p=it.edit('mean-preserving-class-path-normalization',normalize_class_paths,reason='One parameter-only geometric normalization specified87f. Remove the common class head, derive a conservative input-Linfinity sensitivity bound for each original class direction from absolute convolution/head paths, and rescale that direction by mean(bound)/bound. Unlike raw head-row normalization, positive hidden-channel rescaling cancels. The bounds vary354..515 and the undercalled shirt direction is smallest, but class counts do not uniformly follow the bounds; this is a heuristic to be tested, not a calibration claim. Preserve each current mean development logit by the exact head-bias correction from unconditional meanB. No labels choose factors, no regression/optimizer, no norm, strength or class-subset sweep. All feature tensors remain unchanged.')
it.use_data('practice.pt');ref=cached('i84-centered-forefoot-practice');ix=split_ids('confirm');out=it.probe(p,tag='class-path-practice',split='all',cache='i84-centered-forefoot-practice',keep=True);print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='class-path-development',ids=torch.arange(50000),cache='i84-centered-forefoot-development',keep=True);print('DEVELOPMENT_PAIRED',paired(dev_ref,dev));print('MEAN_LOGIT_MAX_ERROR',float((dev['z'].mean(0)-dev_ref['z'].mean(0)).abs().max()))
y=dev['y'];op=dev_ref['z'].argmax(1);np=dev['z'].argmax(1);print('CLASS_CHANGES',json.dumps({'rescues':torch.bincount(y[(op!=y)&(np==y)],minlength=10).tolist(),'regressions':torch.bincount(y[(op==y)&(np!=y)],minlength=10).tolist()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(dev_ref['z'],dev_ref['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One fixed parameter-only original class-direction path-bound normalization with exact mean-logit preservation. Confirmation{baseacc:.4f}->{editacc:.4f};development{devbase:.4f}->{devedit:.4f}. No norm/strength/subset sweep; positivehiddenrescaling identity checked without model execution.')
r=read('research-state.json');r.update(iteration=88,next_iteration=89,incumbent='iter-88.pt',incumbent_hash=sha('iter-88.pt'),updated_unix=time.time(),next='Inspect88 parameter-only class-path normalization. This is the one predeclared full normalization; do not sweep norm definitions, strengths or class subsets. If rejected, close geometricheadnormalization; if selected currentZ refs88 while84A/Bremaincompatible. Formulaauditor needs88 compactmean_b. Continue distinct mechanism investigation; final/reference sealed.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Class head directions relative commonhead rescaled by mean parameter-only absolute-path sensitivity divided by each classbound; unconditional current84 meanlogits restored88.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i88-class-path-practice','development_diagnostic':'i88-class-path-development','full_current_development_cache':'i88-class-path-development','compatible_a_cache':'i84-centered-forefoot-development'},conv1_unchanged=False)
    r.pop('descriptive_paired_uncertainty',None);r['uncertainty']='Adaptively selected parameter-only path normalization on reused editordata; no independent or selection-adjusted claim. Final/reference evaluation sealed.'
else:r['recent_negative_results'].append(f'88 mean-preserving class-path normalization:confirmation{editacc:.4f},development{devedit:.4f};rejected.')
write('research-state.json',r)
