from lab import *
it=Iteration(22,__file__);a=cached('i01-baseline')['b'].flatten(1);b=cached('i02-dim')['b'].flatten(1)
u=(a-b).mean(0);u=u/u.norm();mu=a.mean(0)
for classes,name in [(list(range(10)),'all'),([0,2,3,4,6],'apparel')]:
 for strength in [.25,.5,1.]:
  def edit(s,classes=classes,strength=strength):
   w=s['head.weight'];change=strength*(w[classes]@u)[:,None]*u[None,:]
   w[classes]-=change;s['head.bias'][classes]+=change@mu
  p=it.edit(name+str(strength).replace('.','p'),edit,reason='Suppress measured brightness direction while preserving logits at mean activation; no labels used to derive direction')
  it.probe(p,tag=name+str(strength),split='all',cache='i01-baseline')
it.finish(it.base,'Geometry fixes did not help; test a direction-specific brightness intervention with mean-logit preservation.')
