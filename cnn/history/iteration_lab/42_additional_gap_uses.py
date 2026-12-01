from lab import *
it=Iteration(42,__file__)
for name in ['bag-soft','bag','trouser-soft','trouser']:
 def edit(s,name=name):
  h=s['head.weight'].view(10,16,5,5);strength=.5 if name.endswith('soft') else 1.
  if name.startswith('bag'):
   h[8,14,:2,2]+=strength;h[8,14,3:,2]-=strength
  else:
   h[1,14,3:,2]+=strength;h[1,14,:2,2]-=strength
 p=it.edit(name,edit,reason='Reuse the fine gap detector with upper-versus-lower spatial contrasts for handles and separated trouser legs')
 it.probe(p,tag=name,split='all')
it.finish(it.base,'Horizontal blur eliminates the seam effect as predicted; test whether the same feature offers independent gains for other geometric distinctions.')
