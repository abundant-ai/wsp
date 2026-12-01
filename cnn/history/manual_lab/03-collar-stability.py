import torch
import torch.nn.functional as F
s=torch.load('initial.pt',weights_only=True)
w=s['head.weight'].view(10,16,5,5)
contrast=w[4]-w[2]
top=contrast[:,:2,:]
pad=F.pad(top,(1,1),mode='replicate')
smooth=.25*pad[:,:,:-2]+.5*pad[:,:,1:-1]+.25*pad[:,:,2:]
delta=smooth-top
w[4,:,:2,:]+=.5*delta
w[2,:,:2,:]-=.5*delta
torch.save(s,'03-collar-stability.pt')
