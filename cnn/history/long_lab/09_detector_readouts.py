"""Eight hand-specified connections from inspected contrast features to class logits."""
from lab import candidate
base='c25-contrast-detectors.pt'
def add(w,cls,ch,rows,cols,gain,bias=0):
    w['head.weight'].view(10,16,5,5)[cls,ch,rows,cols]+=gain;w['head.bias'][cls]+=bias
candidate('c26-shirt-collar',base,lambda w:add(w,6,13,0,slice(1,4),3.,-.2),
          'Bright horizontal neck contrast is stronger in shirts than rival apparel; add 3 times this feature with a -.2 offset.',__file__)
def collar_difference(w):
    add(w,6,13,0,slice(1,4),4.,-.2);add(w,6,14,0,slice(1,4),-4.)
candidate('c27-collar-polarity',base,collar_difference,
          'Use signed neck contrast to distinguish collar bands from dark openings rather than generic high-frequency texture.',__file__)
candidate('c28-shirt-seam',base,lambda w:add(w,6,12,slice(1,4),2,4.,-.1),
          'A dark vertical center seam could identify buttoned shirts; test a localized connection instead of whole-image texture.',__file__)
candidate('c29-trouser-gap',base,lambda w:add(w,1,12,slice(3,5),slice(1,4),1.,-.3),
          'Lower vertical-dark contrast is large for trouser leg separation (.827 mean versus .345 for dresses); add a conservative gap cue.',__file__)
candidate('c30-bag-handle',base,lambda w:add(w,8,14,0,slice(1,4),4.,-.2),
          'Dark horizontal neck contrast is largest for bags, consistent with a handle opening; test a top-region handle cue.',__file__)
candidate('c31-central-collar',base,lambda w:add(w,6,13,0,2,3.,-.1),
          'Restrict the collar cue to the center column to avoid shoulder and garment-boundary responses.',__file__)
def independent_branches(w):
    add(w,6,13,0,slice(1,4),3.,-.2)
    add(w,1,12,slice(3,5),slice(1,4),1.,-.3)
    add(w,8,14,0,slice(1,4),4.,-.2)
candidate('c32-three-detectors',base,independent_branches,
          'Predeclared composition of the collar, leg-gap and handle branches tests their interaction across distinct classes.',__file__)
candidate('c33-dress-center',base,lambda w:add(w,3,8,slice(1,4),2,2.,-.2),
          'Bright center-line contrast is stronger in long narrow dresses than T-shirts; use it to reduce T-shirt-to-dress errors.',__file__)
