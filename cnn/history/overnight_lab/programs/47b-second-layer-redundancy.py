from lab import *
check_open()
s=state('iter-47.pt');data=cached('i02-development-baseline');b=data['b']
# Channel4 is excluded from interpretation because it is the selected new pocket
# channel; all other B channels still equal initial. No labels or logits are used.
f=b.permute(1,0,2,3).reshape(16,-1);mu=f.mean(1);z=f-mu[:,None]
cov=z@z.T/z.shape[1];sd=cov.diag().sqrt();corr=cov/(sd[:,None]*sd[None,:]).clamp_min(1e-12)
w=s['conv2.weight'].flatten(1);wn=w.norm(dim=1);cos=w@w.T/(wn[:,None]*wn[None,:]).clamp_min(1e-12)
# Exact weight-only local affine coefficients on a uniform field of intensity0.5.
# These describe a branch of the fixed ReLU circuit, not a fit to activations.
dc=s['conv1.weight'].sum((1,2,3));b1=s['conv1.bias'];active=(dc*.5+b1)>0
sums=s['conv2.weight'].sum((2,3));alpha=sums@(dc*active);beta=sums@(b1*active)+s['conv2.bias']
r={'excluded_channel':4,'feature_correlations':corr.tolist(),'weight_cosines':cos.tolist(),'mean_activations':mu.tolist(),'std_activations':sd.tolist(),'uniform_branch':{'intensity_anchor':.5,'active_first_channels':active.tolist(),'second_preactivation_slope':alpha.tolist(),'second_preactivation_intercept':beta.tolist(),'second_active_at_anchor':(alpha*.5+beta>0).tolist()},'bright_family_pairs':{f'{i},{j}':{'feature_correlation':float(corr[i,j]),'weight_cosine':float(cos[i,j])} for i,j in [(3,6),(3,14),(6,14)]}}
write('diagnostics/i47b-second-layer-redundancy.json',r);print('SECOND_LAYER_REDUNDANCY',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i47b-second-layer-redundancy','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-47.pt'),'development_initial_cache':sha('cache/i02-development-baseline.pt')},'new_model_evaluations':0,'cached_score_operations':'None; unlabeled activation correlations, kernel cosines, and analytical uniform-field affine coefficients from existing weights only.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect second-layer brightness-family redundancy (3,6,14) and weight-only constant-field affine coefficients. All non4 feature channels remain initial; no labels/logits used for this diagnostic. If a physically justified pair is close, examine one exact affine consolidation formula, not a data-fitted regression or pair sweep. Footwear variants remain unselected.');write('research-state.json',r)
