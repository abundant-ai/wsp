from lab import candidate
base='c49-footwear-combined.pt'
def luminance(w):
    for c in [1,3,6,7,9,10]:
        a=w['conv2.weight'][c].clone();w['conv2.weight'][c]=a+.1*(a-a.mean((-1,-2),keepdim=True))
candidate('c56-combined-feature-boundary',base,luminance,
          'The luminance-only second-layer edit tied incumbent accuracy with lower loss; combine it with the one-example footwear improvement.',__file__)
def half(w):w['head.bias'][5]-=.125;w['head.bias'][9]+=.125
candidate('c57-footwear-half',base,half,
          'A half-strength check tests whether the very small footwear gain is sensitive to the chosen correction size.',__file__)
def strong(w):w['head.bias'][5]+=.25;w['head.bias'][9]-=.25
candidate('c58-footwear-strong',base,strong,
          'One double-strength check completes the footwear dose comparison; no automated fitting or sweep follows.',__file__)
