from lab import *
it=Iteration(5,__file__)
for tag in ['i01-baseline','i04-6-whole','i04-6-constant','i04-6-detail']:
 d=diag(tag);ix=split_ids('confirm');print('CONFIRM',tag,metrics(d['z'][ix],d['y'][ix])['accuracy'])
for name,fn in [('apparel-six',lambda s:s['head.weight'].view(10,16,5,5)[:5,6].mul_(.5)),('coat-bias',lambda s:s['head.bias'].__setitem__(4,s['head.bias'][4]+.5)),('shirt-bias',lambda s:s['head.bias'].__setitem__(6,s['head.bias'][6]+.5)),('both-bias',lambda s:s['head.bias'].__setitem__([4,6],s['head.bias'][[4,6]]+.5))]:
 p=it.edit(name,fn,reason='Check whether undercalled apparel classes explain the ablation gain')
 d=it.probe(p,tag=name,split='all',cache='i01-baseline');ix=split_ids('confirm');print('CONFIRM',name,metrics(d['z'][ix],d['y'][ix])['accuracy'])
it.finish(it.base,'Mean-offset controls explain much of the ablation effect; compare selective corrections before promotion.')
