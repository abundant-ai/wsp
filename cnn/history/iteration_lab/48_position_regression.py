from lab import *
it=Iteration(48,__file__);original=state('initial.pt');down=lambda x:F.pad(x[:,:,:-1,:],(0,0,1,0))
for name in ['restore-six','no-new-detail','no-shoe-correction']:
 def edit(s,name=name):
  if name=='restore-six':s['head.weight'][:,150:175]=original['head.weight'][:,150:175]
  if name=='no-new-detail':s['head.weight'][:,350:375]=0
  if name=='no-shoe-correction':
   a=state('i04-6-whole.pt');b=state('i25-shoe-reverse.pt')
   for k in ['head.weight','head.bias']:s[k]-=b[k]-a[k]
 p=it.edit(name,edit,reason='Localize the observed downward-shift regression without changing the natural-input selection rule')
 it.probe(p,tag=name,split='all',transform=down)
it.finish(it.base,'Downward translation is a genuine regression; isolate its source and report it rather than optimizing against transformed or hidden evaluation data.')
