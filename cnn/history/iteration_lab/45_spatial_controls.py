from lab import *
it=Iteration(45,__file__);it.base='i44-top.pt'
for seed in [451,452,453]:
 def edit(s,seed=seed):
  g=torch.Generator().manual_seed(seed);order=torch.randperm(25,generator=g);h=s['head.weight'].view(10,16,25);h[:,14]=h[:,14][:,order]
 p=it.edit('spatial-control-'+str(seed),edit,reason='Negative control: preserve new-feature readout magnitude but scramble its spatial interpretation')
 it.probe(p,tag=str(seed),split='all')
def zero(s):s['head.weight'][:,350:375]=0
p=it.edit('all-new-readouts-off',zero,reason='Ablate all uses of the new fine-detail feature while preserving consolidation')
it.probe(p,tag='all-off',split='all')
it.finish(it.base,'Adopt small top-class offset at 83.50% practice confirmation; spatial controls assess whether feature placement matters.')
