from lab import *
check_open()
natural=cached('i59-centered-parity-practice');mirror=cached('i04-mirror-practice')
assert torch.equal(natural['ids'],mirror['ids'])
current=state(natural['checkpoint']);old=state(mirror['checkpoint'])
for k in [1,3,6]:
    for key in ['conv1.weight','conv1.bias']:assert torch.equal(current[key][k],old[key][k])
# Only these unchanged first-layer outputs are reused. The old full cache must
# never be fed through the current model, whose first-layer5 has changed.
w=current['conv1.weight'][:,0];b=current['conv1.bias'];dc=w.sum((1,2))
g1=(w[1,:,0].sum()-w[1,:,2].sum())/2;g6=(w[6,:,2].sum()-w[6,:,0].sum())/2
q1=(w[1]-dc[1]/9)/g1;q6=(w[6]-dc[6]/9)/g6
# This is a diagnostic brightness-corrected pooled-edge proxy, not an exact
# preactivation or a proposed classifier. Pooling and ReLU do not commute.
def edge(a,k,g):return (a[:,k]-b[k]-dc[k]*(a[:,3]-b[3])/dc[3])/g
first=edge(natural['a'],1,g1);paired_mirror=edge(mirror['a'],6,g6).flip(-1)
second=edge(natural['a'],6,g6);paired_first=edge(mirror['a'],1,g1).flip(-1)
difference=((first-paired_mirror).square().mean((1,2))+(second-paired_first).square().mean((1,2)))/2
v=difference.sqrt();y=natural['y'];pred=natural['z'].argmax(1)
report={'scope':'Kernel geometry and first-layer reflection mismatch only. Sources1/3/6 explicitly unchanged between old mirror and current59. No changed classifier scores or selection. Pooled brightness correction is an approximate proxy, not exact removal of DC.','kernel':{'dc1':float(dc[1]),'dc6':float(dc[6]),'gain1':float(g1),'gain6':float(g6),'normalized1':q1.tolist(),'normalized6_reflected':q6.flip(-1).tolist(),'normalized_mismatch_norm':float((q1-q6.flip(-1)).norm()),'normalized1_norm':float(q1.norm()),'normalized6_norm':float(q6.norm())},'groups':{}}
for c in range(10):
    for correct in [True,False]:
        mask=(y==c)&((pred==y)==correct)
        report['groups'][LABELS[c]+('_correct' if correct else '_wrong')]={'count':int(mask.sum()),'pair_mismatch_rms_mean':float(v[mask].mean()) if mask.any() else None,'quartiles':v[mask].quantile(torch.tensor([.25,.5,.75])).tolist() if mask.any() else []}
report['overall_rms']=float(difference.mean().sqrt())
write('diagnostics/i67b-opposed-edge-reflection.json',report);print('OPPOSED_EDGE_REFLECTION',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i67b-opposed-edge-reflection-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{'natural_cache':sha('cache/i59-centered-parity-practice.pt'),'mirror_cache':sha('cache/i04-mirror-practice.pt'),'current_checkpoint':sha(natural['checkpoint']),'mirror_checkpoint':sha(mirror['checkpoint'])},'new_model_evaluations':0,'cached_score_operations':'None. Exact channel1/3/6 provenance compatibility, kernel geometry, approximate normalized pooled-edge reflection mismatch stratified by existing predictions. No model selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect67b normalized opposite-edge reflection mismatch. Potential structural projection would pair the DC-removed edge1/6 kernels under horizontal reflection while preserving each original DC and first horizontal moment. Do not treat mismatch as proof that projection improves natural accuracy. Check whether any semantic argument survives the earlier restricted-head symmetry failure. No candidate yet.');write('research-state.json',r)
