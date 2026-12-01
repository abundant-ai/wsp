"""Diagnostic-only installation of opposite-polarity local-contrast features."""
import torch
from lab import Patch,probe,render_channel
hypothesis=('Several wrong-shirt images show checked/striped fabric. Channels 7 and 15 are inactive '
            'on all baseline practice examples. Install opposite-polarity local Laplacian detectors '
            'on first-layer channel 0, normalized by its DC response, with a .12 contrast threshold. '
            'Zero outgoing weights first: this diagnostic must preserve baseline predictions.')
with Patch('05-texture-detectors',hypothesis=hypothesis,source=__file__) as w:
    scale=w['conv1.weight'][0,0].sum()
    stencil=torch.tensor([[0.,-.25,0.],[-.25,1.,-.25],[0.,-.25,0.]])/scale
    for c,sign in [(7,1),(15,-1)]:
        w['conv2.weight'][c].zero_()
        w['conv2.weight'][c,0]=sign*stencil
        w['conv2.bias'][c]=-.12
        w['head.weight'].view(10,16,5,5)[:,c].zero_()
probe('05-texture-detectors.pt',name='05-texture-detectors',hypothesis=hypothesis)
d=torch.load('diagnostics/05-texture-detectors.pt',weights_only=True)
baseline=torch.load('diagnostics/baseline.pt',weights_only=True)
assert torch.equal(d['logits'],baseline['logits'])
strength=d['conv2'][:,[7,15],1:4,1:4].sum((1,2,3))
for cls in range(10):
    for label,mask in [('correct',(d['y']==cls)&(d['pred']==cls)),('wrong',(d['y']==cls)&(d['pred']!=cls))]:
        print(cls,label,'texture_sum_quantiles',torch.quantile(strength[mask],torch.tensor([.25,.5,.75,.9])).tolist())
render_channel('05-texture-detectors.pt','05-texture-detectors','conv2',7,'texture-positive.png')
render_channel('05-texture-detectors.pt','05-texture-detectors','conv2',15,'texture-negative.png')
