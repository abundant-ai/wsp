from lab import *
it=Iteration(29,__file__);it.base='i28-shirt.pt'
for name,th,rows,strength in [('weak-threshold',-.02,[1,2,3],2.),('strong-threshold',-.1,[1,2,3],2.),('upper',-.05,[0,1],2.),('middle',-.05,[1,2],3.),('lower',-.05,[3,4],3.)]:
 def edit(s,th=th,rows=rows,strength=strength):
  s['conv1.bias'][2]=th;h=s['head.weight'].view(10,16,5,5);h[6,14]=0;h[6,14,rows,2]=strength
 p=it.edit(name,edit,reason='Localize seam correction spatially and test threshold sensitivity')
 it.probe(p,tag=name,split='all')
it.finish(it.base,'Adopt fine seam readout by practice accuracy (one-example gain); retain caution because cross-entropy worsens.')
