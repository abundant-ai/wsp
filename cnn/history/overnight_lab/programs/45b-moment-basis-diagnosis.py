from lab import *
check_open()
s=state('iter-45.pt');w=s['conv1.weight'][:,0];b=s['conv1.bias']
x=torch.tensor([[-1.,0,1]]).expand(3,3);y=x.T
# One prespecified physical basis: broad brightness3, right edge6, and
# vertically biased brightness7. Solve three exact kernel-moment identities.
# This is square linear algebra on existing weights, not regression on examples.
basis=[3,6,7]
mom=torch.stack([w.sum((1,2)),(w*x).sum((1,2)),(w*y).sum((1,2))])
matrix=mom[:,basis];coeff=torch.linalg.solve(matrix.double(),mom[:,2].double()).float()
offset=b[2]-(coeff*b[basis]).sum();kernel=w[2]-(coeff[:,None,None]*w[basis]).sum(0)
ratio=w[2].sum()/w[3].sum();oldoffset=b[2]-ratio*b[3]
r={'basis':basis,'moment_matrix':matrix.tolist(),'target_moments':mom[:,2].tolist(),'coefficient':coeff.tolist(),'offset':float(offset),'moment_residual':(matrix@coeff-mom[:,2]).tolist(),'kernel_residual_norm':float(kernel.norm()),'dc_only_kernel_residual_norm':float((w[2]-ratio*w[3]).norm()),'condition_number':float(torch.linalg.cond(matrix.double())),'datasets':{}}
for name,cachename in [('practice','i36-pocket-top-practice'),('development','i02-development-baseline')]:
    a=cached(cachename);actual=a['a'][:,2];new=(a['a'][:,basis]*coeff[None,:,None,None]).sum(1)+offset;old=ratio*a['a'][:,3]+oldoffset
    g={}
    for label,recon in [('moment_basis',new),('dc_only',old)]:
        residual=actual-recon
        g[label]={'mean':float(residual.mean()),'rms':float(residual.square().mean().sqrt()),'centered_rms':float((residual-residual.mean()).square().mean().sqrt()),'negative_reconstruction_fraction':float((recon<0).float().mean()),'class_rms':[float(residual[a['y']==k].square().mean().sqrt()) for k in range(10)]}
    r['datasets'][name]=g
write('diagnostics/i45b-moment-basis.json',r);print('MOMENT_BASIS',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i45b-moment-basis-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-45.pt'),'practice_cache':sha('cache/i36-pocket-top-practice.pt'),'development_cache':sha('cache/i02-development-baseline.pt')},'new_model_evaluations':0,'cached_score_operations':'No candidate logits. Exact DC/x/y kernel-moment solve and cached first-layer reconstruction residuals; no regression, numerical optimizer or data-fitted coefficients.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect one exact three-moment basis decomposition for channel2 using brightness3/right-edge6/vertical-brightness7. Coefficients come only from existing kernels. If pooled reconstruction worsens, do not pursue it; no alternative basis sweep or regression fit. Current selected model remains iteration36.');write('research-state.json',r)
