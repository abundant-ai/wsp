from lab import *
it=Iteration(37,__file__);original=state('initial.pt')
for name in ['restore-six','remove-shoe-bias','remove-shoe-projection','remove-seam','remove-consolidation-and-seam']:
 def edit(s,name=name):
  if name=='restore-six':s['head.weight'][:,150:175]=original['head.weight'][:,150:175]
  if name=='remove-shoe-bias':s['head.bias'][7]-=.5
  if name=='remove-shoe-projection':
   before=state('i09-sneaker.pt');after=state('i25-shoe-reverse.pt')
   for k in ['head.weight','head.bias']:s[k]-=after[k]-before[k]
  if name=='remove-seam':s['head.weight'][:,350:375]=original['head.weight'][:,350:375]
  if name=='remove-consolidation-and-seam':
   s['conv1.weight'][2]=original['conv1.weight'][2];s['conv1.bias'][2]=original['conv1.bias'][2]
   s['conv2.weight'][:,[1,2]]=original['conv2.weight'][:,[1,2]];s['conv2.bias']=original['conv2.bias'].clone();s['conv2.weight'][14]=original['conv2.weight'][14]
   s['head.weight'][:,350:375]=original['head.weight'][:,350:375]
 p=it.edit(name,edit,reason='Remove one accumulated mechanism while retaining other edits')
 it.probe(p,tag=name,split='all')
it.finish(it.base,'Clipped two-unit circuit does not repay its capacity cost; ablate accumulated components to test their continued necessity.')
