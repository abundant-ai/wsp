from lab import *
it=Iteration(1,__file__)
d=it.probe(tag='baseline',split='all',keep=True)
w=state(it.base)
print('CONFUSION',metrics(d['z'],d['y'])['confusion'])
for k in ['a','b']:
 a=d[k];print(k,'mean',a.mean((0,2,3)).tolist(),'active',(a>0).float().mean((0,2,3)).tolist())
for c in range(16):
 h=w['head.weight'].view(10,16,5,5)[:,c];print('channel',c,'headclassnorm',h.flatten(1).norm(dim=1).tolist())
print('conv1',w['conv1.weight'].flatten(1).tolist(),'bias',w['conv1.bias'].tolist())
it.finish(it.base,'Baseline characterization; preserve original pending causal probes.')
