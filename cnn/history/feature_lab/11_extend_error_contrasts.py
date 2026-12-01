from common import *
sets=data();s=load('input/base.pt');parent=load('candidates/09-coat-error-direction.pt')
d=sets['derive'];h=d['h'].double();y=d['y'];z=d['z'].double();values,labels=z.topk(2,dim=1);margin=values[:,0]-values[:,1];p=labels[:,0]
dirs={};reports={}
for c in [0,2]:
    use=(p==c)&(margin<3);deltas=[];counts=[]
    for lo in [0,.5,1,1.5,2,2.5]:
        group=use&(margin>=lo)&(margin<lo+.5);bad=group&(y!=c);good=group&(y==c)
        if min(int(bad.sum()),int(good.sum()))>=20:
            deltas.append(h[bad].mean(0)-h[good].mean(0));counts.append([int(bad.sum()),int(good.sum())])
    delta=torch.stack(deltas).mean(0);hu=h[use];zu=z[use]
    cross=(hu-hu.mean(0)).T@(zu-zu.mean(0))/len(hu)
    U,S,_=torch.linalg.svd(cross,full_matrices=False);U=U[:,S>S.max()*1e-7]
    v=delta-U@(U.T@delta);v=v/v.norm();center=(h[use&(y!=c)].mean(0)+h[use&(y==c)].mean(0))/2
    q=(h-center)@v;scale=q[use].std();dirs[str(c)]={'v':v.float().cpu(),'center':center.float().cpu(),'scale':scale.float().cpu(),'class':c}
    ds=sets['diagnose'];zz=ds['z'];yy=ds['y'];vv,tt=zz.topk(2,dim=1);us=(tt[:,0]==c)&((vv[:,0]-vv[:,1])<3)
    qq=(ds['h'].double()-center)@v/scale
    reports[str(c)]={'bins_bad_good':counts,'derive_bad_good':[float((q[use&(y!=c)]/scale).mean()),float((q[use&(y==c)]/scale).mean())],'diagnose_bad_good':[float(qq[us&(yy!=c)].mean()),float(qq[us&(yy==c)].mean())]}
torch.save(dirs,'directions11.pt');write('diagnosis11.json',reports);print(json.dumps(reports),flush=True)
def suppress(base,r,strength):
    edit={k:v.clone() for k,v in base.items()};dw=-strength*r['v']/r['scale'];c=r['class'];edit['head.weight'][c]+=dw;edit['head.bias'][c]-=dw@r['center'];return edit
evaluate('11-coat-plus-pullover-error',suppress(parent,dirs['2'],.25),sets,
 'Extend the successful confidence-matched error-contrast mechanism to pullover. Direction is derived against the fixed original base, not repeatedly fitted to the current candidate residuals. Add to the accepted coat branch.',__file__)
evaluate('11-coat-plus-top-error',suppress(parent,dirs['0'],.25),sets,
 'Independent top-error numerical direction, with the same explicit quarter-logit intervention, added to accepted coat branch.',__file__)
evaluate('11-coat-reversed-control',suppress(s,load('directions08.pt')['4'],-.25),sets,
 'Opposite-sign control for09: increase the direction associated with false coat predictions at exactly the same magnitude. Diagnostic control chosen after observing09, not a preregistered blind test.',__file__)
