from lab import *
it=Iteration(83,__file__)
def tangential_line_projection(s):
    w0=s['conv1.weight'][0,0];w7=s['conv1.weight'][7,0]
    row_sums=w0.sum(1).clone();column_sums=w7.sum(0).clone()
    w0.copy_(w0.mean(1,keepdim=True).expand_as(w0).clone())
    w7.copy_(w7.mean(0,keepdim=True).expand_as(w7).clone())
    assert torch.allclose(w0.sum(1),row_sums,atol=2e-7,rtol=0)
    assert torch.allclose(w7.sum(0),column_sums,atol=2e-7,rtol=0)
raw=it.edit('tangential-line-projection',tangential_line_projection,reason='Calibration-only intermediate, ineligible for selection. First-layer0 has a horizontal dark-line profile (positive outer rows, negative middle), while7 has the analogous vertical-line profile. Test one joint geometric projection that removes variation along each intended line: average0 within each row and7 within each column. This preserves every perpendicular profile coefficient, total DC and original biases exactly up to roundoff; unlike80 it does not remove learned DC. It discards tangential texture/phase sensitivity that may be useful, so natural data must decide. No channel-subset, projection-strength or threshold sweep; this is one paired line-mechanism test, not automatic filter selection.')
x=torch.zeros(8,1,28,28);x[1]=.8;x[2,:,13:16,:]=.8;x[3]=.8;x[3,:,13:16,:]=0;x[4,:,:,13:16]=.8;x[5]=.8;x[5,:,:,13:16]=0
yy,xx=torch.meshgrid(torch.arange(28),torch.arange(28),indexing='ij');x[6,0]=((yy+xx)%2).float()*.8;x[7,0]=((yy-xx).abs()<=1).float()*.8
control={}
for label,p in [('old',it.base),('projected',raw)]:
    control[label]=it.probe(p,tag=label+'-line-controls',ids=torch.arange(8),transform=lambda _:x.cuda(),keep=True)
proof={'horizontal_profile_max_error':float((control['old']['a'][:4,0]-control['projected']['a'][:4,0]).abs().max()),'vertical_profile_max_error':float((control['old']['a'][[0,1,4,5],7]-control['projected']['a'][[0,1,4,5],7]).abs().max()),'synthetic_scope':'Black/white fields and infinite-axis bright/dark bars. Axis-aligned profile responses must remain unchanged; diagonal/checkerboard responses may change. Synthetic accuracy has no meaning.','controls':{label:{'a0_peak':a['a'][:,0].flatten(1).max(1).values.tolist(),'a7_peak':a['a'][:,7].flatten(1).max(1).values.tolist()} for label,a in control.items()}}
assert max(proof['horizontal_profile_max_error'],proof['vertical_profile_max_error'])<1e-6
write('diagnostics/i83-line-profile-controls.json',proof);print('LINE_PROFILE_PROOF',json.dumps(proof))
it.use_data('development.pt');rawdev=it.probe(raw,tag='raw-line-reference-development',ids=torch.arange(50000));base_dev=diag('i59-centered-parity-development');mean_logit_delta=(rawdev['z']-base_dev['z']).mean(0)
compact=Path('diagnostics/replay-inputs/i83-mean-logit-delta.pt');assert not compact.exists();torch.save({'mean_logit_delta':mean_logit_delta},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'base_diagnostic_hash':sha('diagnostics/i59-centered-parity-development.pt'),'raw_diagnostic_hash':sha('diagnostics/i83-raw-line-reference-development.pt'),'derivation':'Exact unconditional mean(raw projected development logits minus selected59 logits). Labels unused; no fitted coefficient.'})
def preserve_output_means(s):
    s['head.bias']-=mean_logit_delta
p=it.edit('mean-preserving-tangential-lines',preserve_output_means,base=raw,reason='Predeclared eligible candidate for the joint line-axis projection: subtract the exact unconditional development mean-logit change. This preserves current mean class scores while testing tangential-feature sensitivity. Raw intermediate is ineligible, no alternate correction or strength selection.')
it.use_data('practice.pt');ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='centered-lines-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out));it.use_data('development.pt');dev=it.probe(p,tag='centered-lines-development',ids=torch.arange(50000),keep=True)
print('DEVELOPMENT_PAIRED',paired(base_dev,dev));print('MEAN_LOGIT_MAX_ERROR',float((dev['z'].mean(0)-base_dev['z'].mean(0)).abs().max()))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base_dev['z'],base_dev['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One joint tangential-axis projection of horizontal0/vertical7 line kernels, preserving perpendicular profiles and DC. Only unconditional mean-logit-restored candidate eligible. Confirmation{baseacc:.4f}->{editacc:.4f};development{devbase:.4f}->{devedit:.4f}. No subset or strength sweep.')
r=read('research-state.json');r.update(iteration=83,next_iteration=84,incumbent='iter-83.pt',incumbent_hash=sha('iter-83.pt'),updated_unix=time.time(),next='Inspect83 joint line-axis projection. Axis-aligned synthetic profiles are preserved, but tangential variations may be useful on real garments. Do not sweep individual channels, strengths or thresholds. If selected, current first-layer caches become i83-centered-lines-*; otherwise retain59 caches.82 opposite-diagonal average lost2confirmation/4development before slot cost, so no physical implementation. Existing64 garment-placket gap is essentially absent on missedcoats and larger on falsecoats, so no repeatedplacket probe. Formula audit needs83 compact mean-logit input.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' First-layer0 averaged within rows and7 within columns to preserve perpendicular line profiles/DC while removing tangential variation; unconditional development mean logits preserved83.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i83-centered-lines-practice','development_diagnostic':'i83-centered-lines-development','full_current_development_cache':'i83-centered-lines-development','compatible_a_cache':'i83-centered-lines-development'},conv1_unchanged=False)
    r.pop('descriptive_paired_uncertainty',None);r['uncertainty']='Adaptively selected joint line-axis projection on repeatedly reused editor data; no independent generalization claim. Final/reference evaluation sealed.'
else:r['recent_negative_results'].append(f'83 centered tangential-line projection: confirmation{editacc:.4f},development{devedit:.4f}; rejected.')
write('research-state.json',r)
