from common import *
sets=data();s=load('input/base.pt');d=sets['derive'];dirs=load('directions01.pt');out={};new={}
for key,r in dirs.items():
    a,b=r['a'],r['b'];v=r['v'].cuda();center=r['center'].cuda();h=d['h'];y=d['y']
    means=torch.stack([h[y==c].mean(0) for c in range(10)])
    w=(s['head.weight'][a]-s['head.weight'][b]).cuda();w=w/w.norm()
    # Exact linear constraints: zero mean score patch for each non-target class,
    # and no component along the existing pair margin. No loss minimization.
    constraints=torch.stack([w]+[means[c]-center for c in range(10) if c not in [a,b]],dim=1).double()
    q,_=torch.linalg.qr(constraints,mode='reduced');vv=v.double()-q@(q.T@v.double());vv=(vv/vv.norm()).float()
    z=score(s,d);top=z.topk(2,dim=1).indices
    pair=(((top[:,0]==a)&(top[:,1]==b))|((top[:,0]==b)&(top[:,1]==a)))&((z[:,a]-z[:,b]).abs()<2)&((y==a)|(y==b))
    values=(h-center)@vv;scale=values[pair].std().clamp_min(1e-6)
    nr=dict(r,v=vv.cpu(),scale=scale.cpu());new[key]=nr
    report={'retained_direction_cosine':float(v@vv),'max_constraint_error':float((constraints.T@vv.double()).abs().max()),'before_class_mean':[float(((h[y==c]-center)@v/r['scale'].cuda()).mean()) for c in range(10)],'after_class_mean':[float((values[y==c]/scale).mean()) for c in range(10)]}
    out[key]=report
torch.save(new,'directions03.pt');write('diagnosis03.json',out);print(json.dumps(out,indent=2),flush=True)
evaluate('03-constrained-shoe',add_pair(s,new['7-9'],.5),sets,
 '02 improved sneaker/boot classes but regressed sandals. Orthogonalize the numerical direction against all non-target class mean offsets and the current margin, then apply the same 0.5-logit-RMS intervention. Constraints use derive data only.',__file__)
