from lab import *
it=Iteration(24,__file__);base=cached('i20-incumbent');mu=base['b'].flatten(1).mean(0)
for axis,one,two in [('horizontal','left','right'),('vertical','up','down')]:
 u=(cached('i23-'+one)['b']-cached('i23-'+two)['b']).flatten(1).mean(0);u=u/u.norm()
 for pair in [(4,2),(6,0),(7,9)]:
  def edit(s,u=u,pair=pair):
   a,b=pair;w=s['head.weight'];change=.25*((w[a]-w[b])@u)*u;w[a]-=change;w[b]+=change;s['head.bias'][a]+=change@mu;s['head.bias'][b]-=change@mu
  p=it.edit(axis+str(pair[0])+str(pair[1]),edit,reason='Target displacement sensitivity only within one ambiguous class pair, preserving their summed score')
  it.probe(p,tag=axis+str(pair),split='all',cache='i01-baseline')
it.finish(it.base,'Global nuisance removal also removes class information; isolate pairwise boundaries while preserving unrelated logits.')
