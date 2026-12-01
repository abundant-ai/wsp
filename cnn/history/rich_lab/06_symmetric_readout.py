"""Candidate 3: remove left/right preferences in brightness-related readout maps."""
from lab import Patch,probe
hypothesis=('The apparel examples are largely centered, approximately bilateral objects. '
            'Channels 4,8,10,12,14 correlate positively with image intensity; their spatial '
            'readout can retain silhouette evidence while sharing weights between left and right. '
            'Symmetrize only those readout maps for apparel classes, retaining directional feature '
            'channels and all footwear/bag readouts. This is a geometric prior, not proven equivariance.')
with Patch('06-symmetric-readout',base='02-shirt-boundary.pt',hypothesis=hypothesis,source=__file__) as w:
    head=w['head.weight'].view(10,16,5,5)
    for cls in [0,1,2,3,4,6]:
        for channel in [4,8,10,12,14]:
            v=head[cls,channel].clone()
            head[cls,channel]=.5*(v+v.flip(-1))
probe('06-symmetric-readout.pt',name='06-symmetric-readout',hypothesis=hypothesis)
