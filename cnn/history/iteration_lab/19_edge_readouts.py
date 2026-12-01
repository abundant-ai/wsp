from lab import *
it=Iteration(19,__file__)
for name,kind,strength in [('sandal-soft','horizontal',.25),('sandal','horizontal',.5),('sandal-strong','horizontal',1.),('texture-sandal','texture',2.),('handle','horizontal',.5)]:
 def edit(s,name=name,strength=strength):
  h=s['head.weight'].view(10,16,5,5)
  if name=='handle':h[8,14,:2,1:4]=strength;h[8,14,3:,1:4]=-strength
  else:
   h[5,14,1:4,1:4]=strength;h[5,14,4,1:4]=-strength
 p=it.edit(name,edit,base='i18-'+kind+'.pt',reason='Use central openings relative to sole texture, or upper handle relative to bag body')
 it.probe(p,tag=name,split='all',cache='i01-baseline')
it.finish(it.base,'Existing edge combinations distinguish footwear openings better than apparel seams; test spatially contrasted readouts.')
