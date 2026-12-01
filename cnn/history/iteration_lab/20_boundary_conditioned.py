from lab import *
it=Iteration(20,__file__);d=it.probe(tag='incumbent',split='all',keep=True)
for a,b in [(4,2),(6,0),(6,2),(7,9),(5,7)]:
 margin=d['z'][:,a]-d['z'][:,b];near=margin.abs()<1
 print('PAIR',a,b,'near counts',[int((near&(d['y']==c)).sum()) for c in [a,b]])
 for name in ['i07-seam','i18-texture','i18-seam','i18-horizontal']:
  feat=cached(name)['b'][:,14];score=feat[:,1:4,1:4].mean((1,2))
  print(name,[round(float(score[near&(d['y']==c)].mean()),4) for c in [a,b]])
 aa=d['b'][near&(d['y']==a)].mean(0);bb=d['b'][near&(d['y']==b)].mean(0);delta=aa-bb
 print('channel differences',delta.mean((1,2)).tolist())
 print('top locations',[(int(k),round(float(delta.flatten()[k]),3)) for k in delta.abs().flatten().topk(8).indices])
it.finish(it.base,'Condition feature analysis on ambiguous class margins to distinguish new information from signals already used by the classifier.')
