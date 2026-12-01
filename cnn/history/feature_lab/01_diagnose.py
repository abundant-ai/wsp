from common import *
sets=data();s=load('input/base.pt');d=sets['derive'];vset=sets['diagnose']
out={};directions={}
for a,b in [(0,6),(2,4),(2,6),(4,6),(5,7),(7,9)]:
    r=pair_direction(d,s,a,b);directions[f'{a}-{b}']=r
    entry={k:v for k,v in r.items() if not isinstance(v,torch.Tensor)}
    for name,ds in [('derive',d),('diagnose',vset)]:
        z=score(s,ds);y=ds['y'];q=(ds['h']-r['center'].cuda())@r['v'].cuda()/r['scale'].cuda();top=z.topk(2,dim=1).indices
        pair=(((top[:,0]==a)&(top[:,1]==b))|((top[:,0]==b)&(top[:,1]==a)))&((z[:,a]-z[:,b]).abs()<2)
        entry[name]={}
        for c in [a,b]:
            ix=pair&(y==c)
            entry[name][str(c)]={'n':int(ix.sum()),'mean_q':float(q[ix].mean()),'std_q':float(q[ix].std()),'correct_sign_fraction':float(((q[ix]>0) if c==a else (q[ix]<0)).float().mean())}
    out[f'{a}-{b}']=entry
torch.save(directions,'directions01.pt');write('diagnosis01.json',out)
print(json.dumps(out,indent=2),flush=True)
print('BASE',json.dumps({k:metrics(score(s,ds),ds['y'],ds['z']) for k,ds in sets.items()}),flush=True)
