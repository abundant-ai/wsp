"""Four explicit contrast detectors, initially disconnected from predictions."""
import torch
from lab import candidate
def install(w):
    vertical=torch.tensor([[-1/6,1/3,-1/6]]*3)
    horizontal=vertical.T
    gain=w['conv1.weight'][5,0].sum()
    for c,kernel in [(8,vertical),(12,-vertical),(13,horizontal),(14,-horizontal)]:
        w['conv2.weight'][c].zero_();w['conv2.weight'][c,5]=kernel/gain
        w['conv2.bias'][c]=-.06;w['head.weight'].view(10,16,5,5)[:,c].zero_()
candidate('c25-contrast-detectors','c17-filter-detail.pt',install,
          'Use four practice-inactive channels for bright/dark vertical and horizontal contrast, normalized by input-filter DC gain; outgoing weights zero.',__file__,split='all')
d=torch.load('diagnostics/c25-contrast-detectors-all.pt',weights_only=True)
pieces=[torch.load('diagnostics/c17-filter-detail-'+s+'.pt',weights_only=True) for s in ['screen','confirm']]
z=torch.empty(2000,10)
for p in pieces:z[p['indices']]=p['logits']
assert torch.equal(z,d['logits'])
b=d['conv2'];y=d['y'];pred=d['pred']
for c in [8,12,13,14]:
    for region,v in [('center',b[:,c,1:4,2].sum(1)),('neck',b[:,c,0,1:4].sum(1)),('lower',b[:,c,3:5,1:4].sum((1,2)))]:
        print('detector',c,region,'class_means',[round(float(v[y==i].mean()),4) for i in range(10)],
              'shirt_wrong',round(float(v[(y==6)&(pred!=6)].mean()),4),'shirt_right',round(float(v[(y==6)&(pred==6)].mean()),4))
