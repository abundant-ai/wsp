import torch
s=torch.load('01-detectors.pt',weights_only=True)
w=s['head.weight'].view(10,16,5,5)
for channel in (0,7):
    w[4,channel,2:5,2]=4.
    w[2,channel,2:5,2]=-2.
s['head.bias'][4]-=.24
s['head.bias'][2]+=.12
torch.save(s,'02-seam-readout.pt')
