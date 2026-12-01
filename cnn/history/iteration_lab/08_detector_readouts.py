from lab import *
it=Iteration(8,__file__)
for name in ['shirt','bag','sandal','trouser','boot','combined']:
 def edit(s,name=name):
  h=s['head.weight'].view(10,16,5,5)
  if name in ['shirt','combined']:h[6,14,1:4,2]+=2
  if name in ['bag','combined']:h[8,14,:2,1:4]+=2
  if name in ['sandal','combined']:h[5,14,2:,1:4]+=2
  if name in ['trouser','combined']:h[1,14,2:,2]+=1
  if name in ['boot','combined']:h[9,14,:2,2]+=2
 p=it.edit(name,edit,base='i07-seam-disconnected.pt',reason='Connect geometrically specified gap evidence; no fitted coefficients')
 it.probe(p,tag=name,split='all',cache='i01-baseline')
it.finish(it.base,'Seam detector is not selective enough for apparel diagnosis; test its measured gap/handle signals in other classes.')
