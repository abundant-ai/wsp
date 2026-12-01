from lab import *
it=Iteration(25,__file__);it.base='i24-horizontal79.pt'
base=cached('i20-incumbent');mu=base['b'].flatten(1).mean(0);u=(cached('i23-left')['b']-cached('i23-right')['b']).flatten(1).mean(0);u/=u.norm()
for name,pair,scale in [('coat-pullover',(4,2),.25),('shoe-stronger',(7,9),.125),('shoe-reverse',(7,9),-.25)]:
 def edit(s,pair=pair,scale=scale):
  a,b=pair;w=s['head.weight'];change=scale*((w[a]-w[b])@u)*u;w[a]-=change;w[b]+=change;s['head.bias'][a]+=change@mu;s['head.bias'][b]-=change@mu
 p=it.edit(name,edit,reason='Combination and dose/reversal checks for pair-specific horizontal correction')
 it.probe(p,tag=name,split='all',cache='i01-baseline')
# Norm-matched orthogonal control for the same class pair.
g=torch.Generator().manual_seed(25);v=torch.randn(400,generator=g);v-=u*(v@u);v/=v.norm();w=state('iter-24.pt');delta=state(it.base)['head.weight']-w['head.weight'];size=delta[7].norm()
def random_edit(s):
 s['head.weight'][7]+=size*v;s['head.weight'][9]-=size*v;s['head.bias'][7]-=size*(v@mu);s['head.bias'][9]+=size*(v@mu)
p=it.edit('random-control',random_edit,base='iter-24.pt',reason='Same update norm in an unrelated direction')
it.probe(p,tag='random',split='all',cache='i01-baseline')
it.finish(it.base,'Adopt pair-specific horizontal shoe correction by the prespecified practice rule; its one-example confirmation gain is weak evidence.')
