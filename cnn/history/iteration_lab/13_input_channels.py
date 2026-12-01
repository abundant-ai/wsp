from lab import *
it=Iteration(13,__file__)
for c in range(8):
 def edit(s,c=c):s['conv2.weight'][:,c]*=.5
 p=it.edit('half-'+str(c),edit,reason='Locate input-channel dependencies and available capacity before repurposing a filter')
 it.probe(p,tag='half-'+str(c),split='all',cache='i01-baseline')
it.finish(it.base,'Vertical realignment trades one apparel confusion for another; probe early-feature dependencies before constructing finer detectors.')
