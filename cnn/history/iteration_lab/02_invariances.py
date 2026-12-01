from lab import *
it=Iteration(2,__file__)
base=cached('i01-baseline')
for name,fn in [('flip',lambda x:x.flip(-1)),('dim',lambda x:x*.7),('bright',lambda x:(x*1.3).clamp(0,1)),('background',lambda x:x*.95+.05),('right',lambda x:F.pad(x[:,:,:,:-1],(1,0))),('left',lambda x:F.pad(x[:,:,:,1:],(0,1))),('down',lambda x:F.pad(x[:,:,:-1,:],(0,0,1,0))),('up',lambda x:F.pad(x[:,:,1:,:],(0,0,0,1)))]:
 d=it.probe(tag=name,split='all',transform=fn,keep=name in ['dim','flip'])
 print(name,paired(base,d))
 # The same input under a label-preserving transform is a controlled contrast.
 y=d['y']; delta=d['z']-base['z']; print('mean logit delta',delta.mean(0).tolist())
it.finish(it.base,'Measured brightness, reflection, translation sensitivity before choosing any weight edit.')
