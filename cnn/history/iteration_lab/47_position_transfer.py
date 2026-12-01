from lab import *
it=Iteration(47,__file__)
for name,fn in [('left',lambda x:F.pad(x[:,:,:,1:],(0,1))),('right',lambda x:F.pad(x[:,:,:,:-1],(1,0))),('up',lambda x:F.pad(x[:,:,1:,:],(0,0,0,1))),('down',lambda x:F.pad(x[:,:,:-1,:],(0,0,1,0)))]:
 a=it.probe('initial.pt',tag=name+'-initial',split='all',transform=fn)
 b=it.probe(tag=name+'-edited',split='all',transform=fn);print('PAIRED',name,paired(a,b))
it.finish(it.base,'Measure position transfer for the accumulated edit, retaining the checkpoint chosen on natural practice inputs.')
