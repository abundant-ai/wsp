from common import *
guard();s=load('input/base.pt');split=load('input/split.pt');d=load('input/development-features.pt');ids=split['derive']
bank=d['h'][ids];y=d['y'][ids];mu=bank.mean(0);unit=F.normalize(bank-mu,dim=1)
# Replace the40k-example memory by ten explicitly computed class centroids.
# This is label-informed mean construction (not regression or optimized fitting).
# Cosine scores share a query norm, so their argmax is representable by a linear
# head: W=normalized_centroids, b=-W*mu. No extra memory at inference.
centers=F.normalize(torch.stack([unit[y==c].mean(0) for c in range(10)]),dim=1)
proto=(bank-mu)@centers.T
# A single label-free score-scale match for blending with the original scores.
# Match RMS variation of class-centered logits; no validation coefficient search.
basez=d['z'][ids];scale=(basez-basez.mean(1,keepdim=True)).square().mean().sqrt()/(proto-proto.mean(1,keepdim=True)).square().mean().sqrt()
pure={k:v.clone() for k,v in s.items()};pure['head.weight']=centers*scale;pure['head.bias']=-(centers@mu)*scale
blended={k:v.clone() for k,v in s.items()};blended['head.weight']=.8*s['head.weight']+.2*pure['head.weight'];blended['head.bias']=.8*s['head.bias']+.2*pure['head.bias']
report={'compression':'40k examples to10 normalized class centroids','scale':float(scale),'interpretation':'Direct supervised prototype means, not a gradient/optimizer; loses nearest-neighbor multimodality.'}
for name in ['derive','diagnose']:
    ix=split[name];h=d['h'][ix];z=d['z'][ix];yy=d['y'][ix];zp=F.linear(h,pure['head.weight'],pure['head.bias']);zb=F.linear(h,blended['head.weight'],blended['head.bias'])
    unorm=F.normalize(h-mu,dim=1)@centers.T;assert torch.equal(zp.argmax(1),unorm.argmax(1))
    gap=z.topk(2,dim=1).values;gate=(gap[:,0]-gap[:,1])<1
    pred=torch.where(gate,zp.argmax(1),z.argmax(1));ok=pred==yy;old=z.argmax(1)==yy
    r={'centroid_only':metrics(zp,yy,z),'linear_20percent_blend':metrics(zb,yy,z),'conditional_centroid_prediction':{'accuracy':float(ok.double().mean()*100),'gain_pp':float((ok.double()-old.double()).mean()*100),'rescues':int((~old&ok).sum()),'regressions':int((old&~ok).sum())}}
    report[name]=r;print(name,json.dumps(r),flush=True)
torch.save({'centers':centers,'mu':mu,'scale':scale},'centroids09.pt');write('compressed-prototype09.json',report)
for name,state,reason in [('09-centroid-head',pure,'Exact compilation of ten class-centroid cosine decisions into the fixed linear head. Diagnostic memory-compression control, not claimed equivalent to5NN.'),('09-blended-centroid-head',blended,'Explicit80/20 mixture of existing and centroid logits with label-free RMS scale match. Approximation to the conditional memory prototype, not exact compilation.')]:
    save_candidate(name,state,reason,__file__)
record('compressed_activation_prototype',50000,__file__,{'centroids':10,'variants':2,'conditional_global_gate_not_compiled':True})
