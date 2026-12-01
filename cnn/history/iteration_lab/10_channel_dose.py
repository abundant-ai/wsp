from lab import *
it=Iteration(10,__file__);it.base='i09-sneaker.pt';orig=state('initial.pt')
for amount in [0.,.25,.75,1.]:
 def edit(s,amount=amount):s['head.weight'][:,150:175]=orig['head.weight'][:,150:175]*amount
 p=it.edit('six-'+str(amount).replace('.','p'),edit,reason='Dose-response and restoration control for channel-six suppression')
 it.probe(p,tag='six-'+str(amount),split='all',cache='i01-baseline')
it.probe(tag='incumbent-dim',split='all',transform=lambda x:x*.7)
it.finish(it.base,'Adopt sneaker correction: practice confirmation 83.10%; test channel-specific dose and brightness transfer.')
