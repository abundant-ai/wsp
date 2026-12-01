from lab import *
it=Iteration(70,__file__)
def pair_opposite_high_order_edges(s):
    w=s['conv1.weight'][:,0];original=w.clone();dc=w.sum((1,2));ygrid=torch.arange(-1,2,dtype=w.dtype)[:,None].expand(3,3)
    g1=(w[1,:,0].sum()-w[1,:,2].sum())/2
    g6=(w[6,:,2].sum()-w[6,:,0].sum())/2
    assert g1>0 and g6>0
    q1=(w[1]-dc[1]/9)/g1;q6=(w[6]-dc[6]/9)/g6
    common=(q1+q6.flip(-1))/2
    w[1]=common*g1+dc[1]/9
    w[6]=common.flip(-1)*g6+dc[6]/9
    for k in [1,6]:
        w[k]+=((original[k]*ygrid).sum()-(w[k]*ygrid).sum())*ygrid/6
        assert abs(float(((w[k]-original[k])*ygrid).sum()))<2e-6
    assert torch.allclose(w[[1,6]].sum((1,2)),dc[[1,6]],atol=2e-6,rtol=0)
    assert abs(float((w[1,:,0].sum()-w[1,:,2].sum())/2-g1))<2e-6
    assert abs(float((w[6,:,2].sum()-w[6,:,0].sum())/2-g6))<2e-6
raw=it.edit('moment-preserving-opposite-edges',pair_opposite_high_order_edges,reason='Calibration-only intermediate, ineligible for selection. 69c shows rejected68 changed vertical moments1:-0.4154->-0.6469 and6:-0.5535->-0.4076. Largest A1 changes lie at collars/shoulders/hems as well as patterns. Vertical component is only2.1percent of squared weight change, but natural low-frequency inputs may amplify it; causal importance is unproven. Repeat the exact normalized reflection pairing and restore each original vertical first moment by its orthogonal row-linear component. Thus DC and both first moments are preserved, isolating higher-order differences. No mixing strength, channel or offset search. Unconditional output-mean preservation predeclared.')
it.use_data('development.pt');raw_dev=it.probe(raw,tag='moment-edge-reference-development',ids=torch.arange(50000))
base_dev=diag('i59-centered-parity-development');mean_logit_delta=(raw_dev['z']-base_dev['z']).mean(0)
compact=Path('diagnostics/replay-inputs/i70-mean-logit-delta.pt');assert not compact.exists()
torch.save({'mean_logit_delta':mean_logit_delta},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'base_diagnostic_hash':sha('diagnostics/i59-centered-parity-development.pt'),'raw_diagnostic_hash':sha('diagnostics/i70-moment-edge-reference-development.pt'),'derivation':'Exact unconditional mean(raw moment-preserving paired-edge development logits minus selected59 logits); labels unused, no fitted coefficient.'})
def preserve_output_means(s):
    s['head.bias']-=mean_logit_delta
p=it.edit('mean-preserving-moment-paired-edges',preserve_output_means,base=raw,reason='Predeclared final stage of opposite-edge higher-order projection: subtract exact unconditional development mean-logit shift. This restores current class-score means and isolates reflection-paired feature changes. Only this centered candidate is eligible for natural selection; raw intermediate cannot be selected. No label-conditioned calibration, optimizer, threshold search or gain sweep.')
it.use_data('practice.pt');ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='moment-edge-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='moment-edge-development',ids=torch.arange(50000),keep=True)
print('DEVELOPMENT_PAIRED',paired(base_dev,dev));print('VERSUS_UNRESTRICTED_68',paired(diag('i68-paired-edge-development'),dev));print('MEAN_LOGIT_MAX_ERROR',float((dev['z'].mean(0)-base_dev['z'].mean(0)).abs().max()))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base_dev['z'],base_dev['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One full-moment-preserving opposite-edge projection with predeclared mean-logit preservation. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. Raw intermediate not eligible; all probes use new full first-layer execution, no stale A cache.')
r=read('research-state.json');r.update(iteration=70,next_iteration=71,incumbent='iter-70.pt',incumbent_hash=sha('iter-70.pt'),updated_unix=time.time(),next='Inspect70 opposite-edge higher-order projection. Only centered candidate was eligible; do not select raw intermediate or sweep mixing strength. If selected, new first-layer1/6 kernels invalidate58/59 A caches and current caches are i70-moment-edge-*. If rejected, current59 caches remain valid. Formula audit needs70 mean_logit_delta binding.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Opposite first-layer edge1/6 higher-order kernels reflection-paired while preserving DC and both original first moments; current mean logits restored by unconditional head-bias compensation70.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i70-moment-edge-practice','development_diagnostic':'i70-moment-edge-development','full_current_development_cache':'i70-moment-edge-development','compatible_a_cache':'i70-moment-edge-development'},conv1_unchanged=False)
    r['uncertainty']='Adaptively selected structural projection; improvement on natural confirmation and development is not independent evidence. Final/reference evaluation remains sealed.'
else:r['recent_negative_results'].append(f'70 centered moment-preserving opposite edges: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
