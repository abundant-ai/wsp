from lab import *
it=Iteration(3,__file__)
d=cached('i01-baseline');w=state(it.base);ids=torch.where((d['y']==2)|(d['y']==4)|(d['y']==6))[0]
for c in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,15]:
 def intervene(b,c=c):
  b=b.clone();b[:,c]*=.5;return b
 it.probe(tag=f'half-channel-{c}',ids=ids,intervention=('b',intervene))
# Locate exact contributions to coat/pullover and shirt/top margins, without fitting.
for a,b in [(4,2),(6,0),(6,2)]:
 delta=(w['head.weight'][a]-w['head.weight'][b]).view(16,5,5)
 for y in [a,b]:
  for group,mask in [('correct',(d['y']==y)&(d['z'].argmax(1)==y)),('confused',(d['y']==y)&(d['z'].argmax(1)==(b if y==a else a)))]:
   q=d['b'][mask]*delta
   print('margin',a,b,'truth',y,group,'N',int(mask.sum()),'rows',q.mean(0).sum((0,2)).tolist(),'channels',q.mean(0).sum((1,2)).tolist())
it.finish(it.base,'Localized apparel margins with channel ablations and row contributions; no update yet.')
