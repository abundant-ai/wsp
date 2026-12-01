"""Seven follow-ups chosen from the observed structural and calibration interactions."""
from lab import candidate
base='c17-filter-detail.pt'
def footwear(w):w['head.bias'][5]+=.25;w['head.bias'][9]-=.25
candidate('c49-footwear-combined',base,footwear,
          'Two footwear boundary edits individually tied the incumbent; test their interaction without changing apparel.',__file__)
def boundaries(w):
    footwear(w);w['head.bias'][1]+=.5
candidate('c50-independent-boundaries',base,boundaries,
          'Combine the high-precision trouser correction with footwear changes, checking whether small effects accumulate.',__file__)
def lower_shirt(w):w['head.bias'][6]-=.3
candidate('c51-strong-detail-lower-bias','c21-detail-strong.pt',lower_shirt,
          'Stronger contrast may need a smaller shirt offset; combine the .5 contrast dose with the .5 shirt bias.',__file__)
candidate('c52-edge-detail-mid-bias','c23-edge-detail.pt',lambda w:w['head.bias'].__setitem__(6,w['head.bias'][6]-.15),
          'Check whether the edge-detail candidate was limited by the larger shirt correction.',__file__)
def detail2(w,channels):
    for c in channels:
        a=w['conv2.weight'][c].clone();w['conv2.weight'][c]=a+.1*(a-a.mean((-1,-2),keepdim=True))
candidate('c53-luminance-stage2',base,lambda w:detail2(w,[1,3,6,7,9,10]),
          'The global second-layer change had mixed effects; isolate contrast sharpening to brightness-correlated channels.',__file__)
candidate('c54-dark-stage2',base,lambda w:detail2(w,[0,4,5,15]),
          'Complementary isolation: sharpen the darker/edge-related second-layer features rather than all active channels.',__file__)
def pair(w):
    for c in [2,6]:
        a=w['conv1.weight'][c].clone();w['conv1.weight'][c]=a+.25*(a-a.mean())
candidate('c55-filter-pair','c02-shirt-strong.pt',pair,
          'Filters 2 and 6 individually did better than filter 5; test whether the weaker isolated filter should be excluded.',__file__)
