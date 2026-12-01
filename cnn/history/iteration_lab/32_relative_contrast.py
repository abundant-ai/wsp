from lab import *
it=Iteration(32,__file__)
for amount in [.05,.1,.2]:
 def edit(s,amount=amount):s['conv1.weight'][2]-=amount/9;s['conv1.bias'][2]=-.02
 p=it.edit('relative-'+str(amount).replace('.','p'),edit,reason='Replace absolute edge threshold with local-brightness-relative contrast threshold')
 it.probe(p,tag='natural-'+str(amount),split='all')
 it.probe(p,tag='dim-'+str(amount),split='all',transform=lambda x:x*.7)
it.finish(it.base,'Spatial broadening diluted the seam signal; test brightness-relative thresholds motivated by poor dim-input transfer.')
