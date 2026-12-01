"""Follow up boundary errors and feature contributions observed at milestone 25."""
import torch
from lab import candidate,run
base='c02-shirt-strong.pt'
def bias(w,c,v):w['head.bias'][c]+=v
candidate('c10-dress-rebalance',base,lambda w:bias(w,3,-.3),
          'The selected model still sends 21 T-shirts to dress; test the dress correction together with the shirt edit.',__file__)
candidate('c11-top-rebalance',base,lambda w:bias(w,0,.25),
          'The stronger shirt shift sends 30 true T-shirts to shirt; a small T-shirt bias may recover those without undoing all shirt gains.',__file__)
def balance(w):
    w['head.bias'][2]+=.2;w['head.bias'][4]-=.1
candidate('c12-pullover-rebalance','c01-shirt-half.pt',balance,
          'Pullovers lose many examples to coats; pair a .2 pullover boost and -.1 coat adjustment with the smaller shirt correction.',__file__)
def gain(w,c,f):
    w['conv2.weight'][c]*=f;w['conv2.bias'][c]*=f
candidate('c13-channel2-gain',base,lambda w:gain(w,2,1.25),
          'Channel 2 has much better shirt-vs-rival contributions on correct shirts; test 25% amplification causally.',__file__)
candidate('c14-channel11-reduce',base,lambda w:gain(w,11,.8),
          'Channel 11 strongly favors coats over shirts but favors shirts over pullovers; attenuation tests that tradeoff.',__file__)
candidate('c15-channel0-gain',base,lambda w:gain(w,0,1.25),
          'Channel 0 favors shirts over coats more on correct shirts and opposes T-shirts; amplify this existing feature.',__file__)
def sharpen_head(w):
    a=w['head.weight'].view(10,16,5,5)
    for c in [0,1,2,3,4,6]:
        old=a[c].clone();smooth=torch.nn.functional.avg_pool2d(old[:,None],3,1,1,count_include_pad=False)[:,0]
        a[c]=old+.15*(old-smooth)
candidate('c16-readout-detail',base,sharpen_head,
          'Smoothing spatial readouts hurt; test whether strengthening local spatial contrasts helps ambiguous apparel.',__file__)
def detail(w):
    for c in [2,5,6]:
        a=w['conv1.weight'][c].clone();w['conv1.weight'][c]=a+.25*(a-a.mean())
candidate('c17-filter-detail',base,detail,
          'Texture and collars appear in the errors; strengthen the existing local contrast residual of positive-DC filters.',__file__)
run(base,'diag-channel2-off','screen',intervention={'layer':'conv2','channel':2,'scale':0},
    hypothesis='Check dependence on channel 2 before assuming its correlations imply useful edit direction.')
run(base,'diag-channel11-off','screen',intervention={'layer':'conv2','channel':11,'scale':0},
    hypothesis='Measure the behavioral role of channel 11 by a temporary ablation.')
