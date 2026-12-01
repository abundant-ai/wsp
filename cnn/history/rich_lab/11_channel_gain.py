"""Candidate 7: convert the measured temporary intervention to a weight patch."""
from lab import Patch,probe
hypothesis=('The channel-11 amplification fixed 7 and regressed 4 examples on the balanced '
            '1000-example diagnostic subset. Test it on all discovery examples with the current '
            'shirt/dress corrections. Scaling both convolution weights and bias by positive 1.25 '
            'implements the same pooled-feature gain under ReLU and max pooling.')
with Patch('11-channel-gain',base='07-dress-boundary.pt',hypothesis=hypothesis,source=__file__) as w:
    w['conv2.weight'][11] *= 1.25
    w['conv2.bias'][11] *= 1.25
probe('11-channel-gain.pt',name='11-channel-gain',hypothesis=hypothesis)
