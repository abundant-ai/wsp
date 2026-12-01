from lab import *
it=Iteration(82,__file__)
# Reflection of the full28-column input followed by reflection of13 pooled
# columns exactly exposes the reflected first-layer kernel on the original input.
# This uses the first layer's full28-pixel support, unlike the final26-pixel crop.
outputs={};refs={};inputs={'shape_basis_cache':sha('cache/i81-shape-basis.pt')};features={}
basis=cached('i81-shape-basis');shape_control={name:{'a5_peak':float(basis['a'][i,5].max()),'a5_mean':float(basis['a'][i,5].mean())} for i,name in [(10,'main_diagonal_line'),(11,'anti_diagonal_line')]}
del basis
for dataset,n in [('development',50000),('practice',4000)]:
    it.use_data(dataset+'.pt');ids=torch.arange(n);ref_tag='i59-centered-parity-'+dataset;refs[dataset]=cached(ref_tag);captures=[]
    def capture_reflected_diagonal(a):
        captures.append(a[:,5].flip(-1).cpu())
        return a
    it.probe(tag='reflected-feature-'+dataset,ids=ids,transform=lambda x:x.flip(-1),intervention=('a',capture_reflected_diagonal))
    opposite=torch.cat(captures);assert opposite.shape==(n,13,13)
    feature_path='diagnostics/i82-opposite-diagonal-'+dataset+'.pt';assert not Path(feature_path).exists()
    torch.save({'opposite_a5':opposite,'ids':ids,'data_hash':sha(dataset+'.pt'),'checkpoint':it.base,'checkpoint_hash':sha(it.base),'derivation':'Full input horizontal reflection, then pooled first-layer5 reflection; exact reflected-kernel response on original input. All model execution logged as reflected-feature probe.'},feature_path)
    inputs[dataset+'_feature']=sha(feature_path);inputs[dataset+'_current_cache']=sha('cache/'+ref_tag+'.pt')
    offset=[0]
    def average_opposite(a):
        start=offset[0];offset[0]+=len(a);a[:,5]=(a[:,5]+opposite[start:offset[0]].cuda())*.5
        return a
    outputs[dataset]=it.probe(tag='equal-diagonal-average-'+dataset,ids=ids,intervention=('a',average_opposite),cache=ref_tag)
    assert offset[0]==n
    old=refs[dataset]['a'][:,5];centered_old=old-old.mean();centered_other=opposite-opposite.mean()
    features[dataset]={'old_mean':float(old.mean()),'opposite_mean':float(opposite.mean()),'response_difference_rms':float((old-opposite).square().mean().sqrt()),'correlation':float((centered_old*centered_other).sum()/(centered_old.norm()*centered_other.norm()).clamp_min(1e-12))}
mean_delta=(outputs['development']['z']-refs['development']['z']).mean(0)
report={'scope':'A single predeclared equal average of current half-turn-even diagonal5 and its horizontal reflection. This activation intervention is not an architecture-valid candidate and is never selected. A physical implementation would require another first-layer slot and pay its measured consolidation cost. Unconditional development mean logits restored before considering whether the mechanism warrants that later test. No orientation weight, threshold, gain or channel sweep. Mirrored whole-model accuracy is incidental and not selection evidence.','features':features,'existing_geometric_control':shape_control,'mean_logit_delta':mean_delta.tolist(),'datasets':{}}
for dataset in ['development','practice']:
    ref=refs[dataset];raw=outputs[dataset];centered={**raw,'z':raw['z']-mean_delta}
    torch.save(centered,'diagnostics/i82-centered-diagonal-average-'+dataset+'.pt')
    report['datasets'][dataset]={'baseline':metrics(ref['z'],ref['y'])['accuracy'],'raw_diagnostic_only':metrics(raw['z'],raw['y'])['accuracy'],'centered_diagnostic_only':metrics(centered['z'],centered['y'])['accuracy'],'paired_centered':paired(ref,centered)}
    if dataset=='practice':
        ix=split_ids('confirm');report['datasets'][dataset]['confirmation_centered']=metrics(centered['z'][ix],ref['y'][ix])['accuracy'];report['datasets'][dataset]['confirmation_base']=metrics(ref['z'][ix],ref['y'][ix])['accuracy']
    else:report['mean_logit_max_error']=float((centered['z'].mean(0)-ref['z'].mean(0)).abs().max())
    inputs[dataset+'_raw_diagnostic']=sha('diagnostics/i82-equal-diagonal-average-'+dataset+'.pt')
write('diagnostics/i82-opposite-diagonal-report.json',report);print('OPPOSITE_DIAGONAL',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i82-centered-opposite-diagonal','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':'Four probes separately recorded in main ledger: reflected feature and equal-average intervention on each editor set.','cached_score_operations':'One predeclared exact unconditional mean-logit restoration of the equal diagonal average, no fitting or checkpoint selection.'});write(p,rows)
it.finish(it.base,'Opposite-diagonal equal-average activation mechanism test with unconditional mean-logit restoration. Not architecture-valid and never selected; extra first-layer capacity cost excluded and must be paid by any later physical edit.')
r=read('research-state.json');r.update(iteration=82,next_iteration=83,incumbent='iter-82.pt',incumbent_hash=sha('iter-82.pt'),updated_unix=time.time(),next='Inspect82 centered opposite-diagonal average diagnostic. Never select activation intervention. Only consider a physical fixed-weight realization if natural confirmation/development gains warrant paying brightness2 consolidation cost; otherwise close without orientation/strength sweep.81b centerline contrasts reinforce errors/overlap, so no clothing head edit. Current59 stays.');write('research-state.json',r)
