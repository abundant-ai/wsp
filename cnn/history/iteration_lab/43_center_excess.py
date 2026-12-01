from lab import *
it=Iteration(43,__file__);it.base='i42-bag.pt'
for amount in [.1,.25,.5]:
 def edit(s,amount=amount):
  h=s['head.weight'].view(10,16,5,5);h[6,14,1:4,1]-=amount;h[6,14,1:4,3]-=amount
 p=it.edit('flanks-'+str(amount).replace('.','p'),edit,reason='Require excess center detail over neighboring texture, reducing all-over-pattern false positives')
 it.probe(p,tag='flanks'+str(amount),split='all')
def trousers(s):
 h=s['head.weight'].view(10,16,5,5);h[1,14,3:,2]+=.5;h[1,14,:2,2]-=.5
p=it.edit('trouser-combination',trousers,reason='Check interaction of separately useful bag and trouser readouts')
it.probe(p,tag='trouser-combination',split='all')
it.finish(it.base,'Adopt bag spatial contrast at 83.43% practice confirmation; test texture selectivity and combination with trouser signal.')
