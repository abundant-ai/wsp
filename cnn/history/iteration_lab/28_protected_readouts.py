from lab import *
it=Iteration(28,__file__)
for name,kind in [('coat','dark-vertical'),('shirt','dark-vertical'),('protected','dark-vertical'),('bright-protected','bright-vertical'),('shoe','dark-horizontal'),('flat-apparel','dark-horizontal')]:
 def edit(s,name=name):
  h=s['head.weight'].view(10,16,5,5)
  if name in ['coat','protected','bright-protected']:h[4,14,1:4,2]=2
  if name in ['shirt','protected','bright-protected']:h[6,14,1:4,2]=2
  if name in ['protected','bright-protected']:h[1,14,2:,2]=3
  if name=='shoe':h[7,14,2:4,1:4]=.5
  if name=='flat-apparel':
   h[4,14,1:4,2]=-2;h[6,14,1:4,2]=-2;s['head.bias'][[4,6]]+=.12
 p=it.edit(name,edit,base='i27-'+kind+'.pt',reason='Test isolated readouts and protect trousers from the shared central-gap detector')
 it.probe(p,tag=name,split='all')
it.finish(it.base,'Freed feature is behaviorally neutral while disconnected; evaluate selective and protected output connections.')
