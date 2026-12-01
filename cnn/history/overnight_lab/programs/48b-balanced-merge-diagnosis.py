from lab import *
check_open()
s=state('iter-48.pt');dc=s['conv1.weight'].sum((1,2,3));active=(dc*.5+s['conv1.bias'])>0
alpha=s['conv2.weight'].sum((2,3))@(dc*active);ratio=alpha[3]/alpha[14]
h=s['head.weight'].view(10,16,5,5);unilateral=h[:,3];balanced=.5*(h[:,3]-h[:,14]/ratio)
r={'ratio':float(ratio),'readout_norm_unilateral':unilateral.flatten(1).norm(dim=1).tolist(),'readout_norm_balanced':balanced.flatten(1).norm(dim=1).tolist(),'readout_cosines':((h[:,3]*h[:,14]).sum((1,2))/(h[:,3].flatten(1).norm(dim=1)*h[:,14].flatten(1).norm(dim=1))).tolist(),'datasets':{}}
for name,cachename in [('practice','i36-pocket-top-practice'),('development','i02-development-baseline')]:
    b=cached(cachename)['b'];d=b[:,3]-ratio*b[:,14];d-=d.mean(0)
    e1=torch.einsum('nhw,chw->nc',d,unilateral);e2=torch.einsum('nhw,chw->nc',d,balanced)
    r['datasets'][name]={'centered_logit_error_rms_unilateral':float(e1.square().mean().sqrt()),'centered_logit_error_rms_balanced_ideal':float(e2.square().mean().sqrt()),'by_output_unilateral':e1.square().mean(0).sqrt().tolist(),'by_output_balanced_ideal':e2.square().mean(0).sqrt().tolist()}
r['limitation']='Balanced ideal assumes the average of pooled activations is realizable by averaging kernels; actual max-pooling disagreement must be measured before acceptance. No predicted labels/accuracy are computed.'
write('diagnostics/i48b-balanced-merge.json',r);print('BALANCED_MERGE_DIAGNOSIS',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i48b-balanced-merge-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-48.pt'),'practice_cache':sha('cache/i36-pocket-top-practice.pt'),'development_cache':sha('cache/i02-development-baseline.pt')},'new_model_evaluations':0,'cached_score_operations':'Centered logit-error contributions for two prespecified algebraic representations; no candidate accuracy, fitting or coefficient search.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Assess fixed symmetric brightness merge: ideal retained B14=(B14+B3/ratio)/2, merged H14=H14+ratio*H3, unused H3. Weight/kernel averaging may disagree with averaging max-pooled features. If ideal error drops, measure actual averaged-kernel features and mean-preserve the final head; do not sweep mixture weights.');write('research-state.json',r)
