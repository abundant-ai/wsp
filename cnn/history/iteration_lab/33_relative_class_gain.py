from lab import *
it=Iteration(33,__file__)
for c in [4,6,7]:
 for gain in [.9,1.1]:
  def edit(s,c=c,gain=gain):
   w=s['head.weight'];b=s['head.bias'];mw=w.mean(0);mb=b.mean();w[c]=mw+gain*(w[c]-mw);b[c]=mb+gain*(b[c]-mb)
  p=it.edit(f'class-{c}-gain-{gain}'.replace('.','p'),edit,reason='Test relative class evidence gain rather than a fixed class bias')
  it.probe(p,tag=f'{c}-{gain}',split='all')
it.finish(it.base,'Relative contrast did not improve natural-image confirmation; examine whether undercalled classes have mis-scaled evidence.')
