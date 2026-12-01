from lab import *
it=Iteration(9,__file__)
for name,classes,amount in [('sneaker',[7],.5),('shirt-small',[6],.2),('top-small',[0],.2),('coat-small',[4],.2),('pullover',[2],.2),('dress-down',[3],-.2)]:
 def edit(s,classes=classes,amount=amount):s['head.bias'][classes]+=amount
 p=it.edit(name,edit,reason='Isolate residual class-score imbalance after channel-six intervention')
 it.probe(p,tag=name,split='all',cache='i01-baseline')
it.finish(it.base,'Reject seam additions for now; isolate score shifts rather than attributing gains to new features.')
