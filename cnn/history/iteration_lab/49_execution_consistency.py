from lab import *
it=Iteration(49,__file__)
a=it.probe(tag='full',split='all');b=it.probe(tag='cached',split='all',cache='i30-selected')
assert torch.equal(a['z'],b['z']),'Cached and full paths differ'
order=torch.randperm(4000,generator=torch.Generator().manual_seed(49));c=it.probe(tag='reordered',ids=order)
z=torch.empty_like(c['z']);z[order]=c['z'];print('MAX_REORDER_DELTA',float((z-a['z']).abs().max()));assert torch.equal(z.argmax(1),a['z'].argmax(1))
it.finish(it.base,'Full and cached inference agree exactly; changing batch ordering preserves every predicted label.')
