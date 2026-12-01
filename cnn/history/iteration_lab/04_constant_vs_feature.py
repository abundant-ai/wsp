from lab import *
it=Iteration(4,__file__);d=cached('i01-baseline');w=state(it.base)
for c in [6,12]:
 mean=d['b'][:,c].mean(0).flatten();weights=w['head.weight'][:,c*25:(c+1)*25];offset=weights@mean
 for kind in ['whole','constant','detail']:
  def edit(s,c=c,kind=kind,offset=offset):
   if kind!='constant':s['head.weight'][:,c*25:(c+1)*25]*=.5
   if kind=='constant':s['head.bias']-=.5*offset
   if kind=='detail':s['head.bias']+=.5*offset
  p=it.edit(f'{c}-{kind}',edit,reason='Separate mean score shift from input-varying channel evidence')
  it.probe(p,tag=f'{c}-{kind}',split='all',cache='i01-baseline')
it.probe(tag='zero-input',ids=[0],transform=lambda x:x*0,keep=True)
it.finish(it.base,'Dissected channel ablations into constant and varying components; review before adopting.')
