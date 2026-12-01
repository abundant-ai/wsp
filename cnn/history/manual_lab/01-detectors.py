import torch
s=torch.load('initial.pt',weights_only=True)
gain=s['conv1.weight'][4].sum()
kernel=torch.tensor([[-.5,1.,-.5]]*3)/3/gain
for channel,sign in ((0,1.),(7,-1.)):
    s['conv2.weight'][channel].zero_()
    s['conv2.weight'][channel,4]=sign*kernel
    s['conv2.bias'][channel]=-.03
    s['head.weight'][:,channel*25:(channel+1)*25]=0
torch.save(s,'01-detectors.pt')
