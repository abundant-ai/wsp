import torch
import torch.nn.functional as F
from lab import Iteration,paired
it=Iteration(24,__file__)
base=it.probe(tag='position_reference',ids=range(4000))
for dy,dx in [(0,-1),(0,1),(-1,0),(1,0)]:
 def shift(x,dy=dy,dx=dx):
  return F.pad(x,(1,1,1,1))[:,:,1-dy:29-dy,1-dx:29-dx]
 r=it.probe(tag=f'shift_{dy}_{dx}',ids=range(4000),transform=shift)
 print('POSITION_EFFECT',dy,dx,paired(base,r),flush=True)
r=it.probe(tag='gamma_lighten',ids=range(4000),transform=lambda x:x.sqrt())
print('GAMMA_EFFECT',paired(base,r),flush=True)
