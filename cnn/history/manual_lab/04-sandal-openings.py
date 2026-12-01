import torch
s=torch.load('initial.pt',weights_only=True)
s['conv2.weight'][0].zero_()
kernel=torch.tensor([[0.,-.25,0.],[-.25,1.,-.25],[0.,-.25,0.]])
s['conv2.weight'][0,3]=kernel/s['conv1.bias'][3]
s['conv2.bias'][0]=-.35
w=s['head.weight'].view(10,16,5,5)
w[:,0]=0
w[5,0,2:4,1:5]=1.5
w[7,0,2:4,1:5]=-.5
torch.save(s,'04-sandal-openings.pt')
