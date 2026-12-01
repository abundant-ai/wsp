from lab import *
it=Iteration(44,__file__);it.base='i43-trouser-combination.pt'
for name,c,amount in [('coat',4,.1),('shirt-down',6,-.1),('top',0,.1),('dress-down',3,-.1),('sneaker',7,.25),('boot-down',9,-.1)]:
 def edit(s,c=c,amount=amount):s['head.bias'][c]+=amount
 p=it.edit(name,edit,reason='Recheck small class offsets after feature additions, rather than retaining obsolete calibration')
 it.probe(p,tag=name,split='all')
it.finish(it.base,'Retain combined gap readouts at 83.47% practice confirmation; recheck offsets after the changed feature distribution.')
