import torch
from lab import Iteration,paired
it=Iteration(17,__file__)
base=it.probe(tag='ablation_reference',ids=range(4000),keep=True)
for k in range(8):
 def ablate(a,k=k):
  a=a.clone();a[:,k]=0;return a
 r=it.probe(tag=f'diagnostic_ablate_a{k}',ids=range(4000),intervention=('a',ablate))
 print('ABLATION_EFFECT',k,paired(base,r),flush=True)
b=base['b'].permute(1,0,2,3).flatten(1);b=b-b.mean(1,keepdim=True)
c=torch.nn.functional.normalize(b,dim=1)
print('B_CORRELATIONS',c@c.T)
