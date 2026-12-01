from lab import *
it=Iteration(31,__file__)
for name,weights in [('center-wide',[0,0,.75,.25,0]),('center-balanced',[0,.15,.7,.15,0]),('left-offset',[0,.25,.75,0,0]),('horizontal-control',[0,0,1,0,0])]:
 def edit(s,name=name,weights=weights):
  h=s['head.weight'].view(10,16,5,5);h[6,14]=0
  for col,v in enumerate(weights):h[6,14,1:4,col]=2*v
  if name=='horizontal-control':s['conv1.weight'][2,0]=s['conv1.weight'][2,0].T.clone()
 p=it.edit(name,edit,reason='Test whether narrow spatial alignment explains failure to transfer under one-pixel shifts')
 it.probe(p,tag=name,split='all')
it.finish(it.base,'Seam correction beats a constant bias but fails shift transfer; probe spatial tolerance before claiming a robust mechanism.')
