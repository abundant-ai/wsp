from common import *
sets=data();s=load('input/base.pt');d=sets['derive'];h=d['h'].double();z=d['z'].double();y=d['y']
out={};dirs={}
for a,b in [(0,6),(2,6),(4,6),(7,9)]:
    margin=z[:,a]-z[:,b];top=z.topk(2,dim=1).indices
    pair=(((top[:,0]==a)&(top[:,1]==b))|((top[:,0]==b)&(top[:,1]==a)))&((y==a)|(y==b))&(margin.abs()<2)
    # Match existing output margin in eight fixed bins to avoid constructing a
    # contrast that merely re-describes the model's current confidence.
    deltas=[];counts=[]
    for low in [-2,-1.5,-1,-.5,0,.5,1,1.5]:
        group=pair&(margin>=low)&(margin<low+.5);aa=group&(y==a);bb=group&(y==b)
        if min(int(aa.sum()),int(bb.sum()))>=20:
            deltas.append(h[aa].mean(0)-h[bb].mean(0));counts.append([int(aa.sum()),int(bb.sum())])
    delta=torch.stack(deltas).mean(0)
    center=(h[pair&(y==a)].mean(0)+h[pair&(y==b)].mean(0))/2
    hp=h[pair];zp=z[pair];cross=(hp-hp.mean(0)).T@(zp-zp.mean(0))/len(hp)
    # Decorrelation is in activation covariance geometry, unlike the Euclidean
    # weight orthogonality used in01. Also preserve non-target class mean scores.
    constraints=torch.cat([cross,torch.stack([h[y==c].mean(0)-center for c in range(10) if c not in [a,b]],dim=1)],dim=1)
    U,S,_=torch.linalg.svd(constraints,full_matrices=False);U=U[:,S>S.max()*1e-7]
    v=delta-U@(U.T@delta);retained=float(v.norm()/delta.norm());v=v/v.norm()
    q=(h-center)@v;scale=q[pair].std()
    r={'a':a,'b':b,'v':v.float().cpu(),'center':center.float().cpu(),'scale':scale.float().cpu()};dirs[f'{a}-{b}']=r
    ds=sets['diagnose'];zz=ds['z'];yy=ds['y'];tt=zz.topk(2,dim=1).indices
    pp=(((tt[:,0]==a)&(tt[:,1]==b))|((tt[:,0]==b)&(tt[:,1]==a)))&((zz[:,a]-zz[:,b]).abs()<2)
    qq=(ds['h'].double()-center)@v/scale
    out[f'{a}-{b}']={'bins':counts,'retained_contrast':retained,'derive_means':[float((q[pair&(y==c)]/scale).mean()) for c in [a,b]],'diagnose_means':[float(qq[pp&(yy==c)].mean()) for c in [a,b]],'cross_cov_max':float((cross.T@v).abs().max())}
torch.save(dirs,'directions07.pt');write('diagnosis07.json',out);print(json.dumps(out,indent=2),flush=True)
evaluate('07-score-matched-coat',add_pair(s,dirs['4-6'],.5),sets,
 'Correct the earlier geometric assumption: Euclidean weight orthogonality does not imply independent information. Match margin bins and remove covariance with existing logits, plus non-target mean shifts. Explicit coat/shirt intervention at unchanged half-logit-RMS scale.',__file__)
