from common import *
sets=data();s=load('input/base.pt');d=sets['derive'];h=d['h'].double();y=d['y'];z=d['z'].double()
values,labels=z.topk(2,dim=1);margin=values[:,0]-values[:,1];p=labels[:,0]
dirs={};reports={}
for c in [6,4]:
    use=(p==c)&(margin<3);deltas=[];counts=[]
    for lo in [0,.5,1,1.5,2,2.5]:
        group=use&(margin>=lo)&(margin<lo+.5);bad=group&(y!=c);good=group&(y==c)
        if min(int(bad.sum()),int(good.sum()))>=20:
            deltas.append(h[bad].mean(0)-h[good].mean(0));counts.append([int(bad.sum()),int(good.sum())])
    delta=torch.stack(deltas).mean(0);hu=h[use];zu=z[use]
    cross=(hu-hu.mean(0)).T@(zu-zu.mean(0))/len(hu)
    U,S,_=torch.linalg.svd(cross,full_matrices=False);U=U[:,S>S.max()*1e-7]
    v=delta-U@(U.T@delta);v=v/v.norm()
    center=(h[use&(y!=c)].mean(0)+h[use&(y==c)].mean(0))/2
    q=(h-center)@v;scale=q[use].std();dirs[str(c)]={'v':v.float().cpu(),'center':center.float().cpu(),'scale':scale.float().cpu(),'class':c}
    ds=sets['diagnose'];zz=ds['z'];yy=ds['y'];vv,tt=zz.topk(2,dim=1);us=(tt[:,0]==c)&((vv[:,0]-vv[:,1])<3)
    qq=(ds['h'].double()-center)@v/scale
    reports[str(c)]={'bins_bad_good':counts,'derive_bad_good':[float((q[use&(y!=c)]/scale).mean()),float((q[use&(y==c)]/scale).mean())],'diagnose_bad_good':[float(qq[us&(yy!=c)].mean()),float(qq[us&(yy==c)].mean())]}
torch.save(dirs,'directions08.pt');write('diagnosis08.json',reports);print(json.dumps(reports),flush=True)
r=dirs['6'];edit={k:v.clone() for k,v in s.items()};dw=-.25*r['v']/r['scale'];edit['head.weight'][6]+=dw;edit['head.bias'][6]-=dw@r['center']
evaluate('08-shirt-error-direction',edit,sets,
 'Find a numerical direction distinguishing false-positive shirt predictions from correct shirt predictions at matched confidence. Remove dependence on existing logits by covariance constraints. Suppress the shirt score by 0.25 RMS along that direction; do not forcibly boost any alternative class.',__file__)
