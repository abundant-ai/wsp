from common import *
sets=data();s=load('input/base.pt');d=sets['derive'];h=d['h'].double();y=d['y'];mu=h.mean(0)
centers=torch.stack([h[y==c].mean(0) for c in range(10)])
# Class-mean span has at most rank9. Its orthogonal complement contains variation
# that cannot distinguish these class means. It may STILL contain useful nonlinear
# class information; intervention, not the PCA label, decides whether it is useful.
u,sv,_=torch.linalg.svd((centers-mu).T,full_matrices=False)
u=u[:,:9];eye=torch.eye(400,device='cuda',dtype=torch.float64);P=eye-u@u.T
res=(h-centers[y])@P;cov=res.T@res/len(res)
eig,vectors=torch.linalg.eigh(cov);v=vectors[:,-1]
v=v/v.norm();projection=torch.outer(v,v)
torch.save({'mu':mu.float().cpu(),'v':v.float().cpu(),'class_span':u.float().cpu(),'eigenvalues':eig.cpu(),'vectors_top5':vectors[:,-5:].float().cpu()},'nuisance05.pt')
out={'top_eigenvalues':eig[-10:].tolist(),'explained_fraction':float(eig[-1]/eig.sum()),'class_mean_projection_max':float(((centers-mu)@v).abs().max()),'head_coupling':(s['head.weight'].cuda().double()@v).tolist()}
write('diagnosis05.json',out);print(json.dumps(out),flush=True)
edit={k:value.clone() for k,value in s.items()};dw=-.5*s['head.weight'].double()@projection.cpu()
edit['head.weight']=(s['head.weight'].double()+dw).float();edit['head.bias']=(s['head.bias'].double()-dw@mu.cpu()).float()
evaluate('05-half-nuisance-PC',edit,sets,
 'Attenuate by half the largest within-class covariance direction orthogonal to the nine class-mean contrasts. Preserve all ten class mean logits algebraically. Numerical direction has no semantic label. Fixed PCA diagnostic, no optimizer or coefficient fitting.',__file__)
# Equivalent causal activation intervention checked against the compiled weights.
ds=sets['diagnose'];vf=v.float();muf=mu.float();patched=ds['h']-.5*(((ds['h']-muf)@vf)[:,None]*vf)
z=F.linear(patched,s['head.weight'].cuda(),s['head.bias'].cuda());actual=score(edit,ds)
write('equivalence05.json',{'max_logit_error':float((z-actual).abs().max()),'prediction_disagreements':int((z.argmax(1)!=actual.argmax(1)).sum())})
