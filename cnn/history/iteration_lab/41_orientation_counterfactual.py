from lab import *
it=Iteration(41,__file__)
for name,dim in [('horizontal',-1),('vertical',-2)]:
 def blur(x,dim=dim):
  if dim==-1:q=F.pad(x,(1,1,0,0),mode='replicate');return .25*q[:,:,:,:-2]+.5*q[:,:,:,1:-1]+.25*q[:,:,:,2:]
  q=F.pad(x,(0,0,1,1),mode='replicate');return .25*q[:,:,:-2]+.5*q[:,:,1:-1]+.25*q[:,:,2:]
 a=it.probe('i26-2-into-1.pt',tag=name+'-before',split='all',transform=blur)
 b=it.probe(tag=name+'-after',split='all',transform=blur);print('SEAM TRANSFER',name,paired(a,b))
it.finish(it.base,'Test orientation-specific blur as a causal intervention on the fine vertical-detail feature.')
