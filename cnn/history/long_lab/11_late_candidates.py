"""After the 100-batch plateau, test further calibration and structural explanations."""
import torch
from lab import mark,run,candidate
mark(100,'c17-filter-detail.pt','No later candidate beat the confirmed 50-batch incumbent; 34 edited checkpoints including one disconnected diagnostic.')
run('c34-filter5-gain.pt','c34-filter5-gain-confirm','confirm',hypothesis='Finish the filter-gain diagnostic started just before the milestone.')
base='c17-filter-detail.pt'
def bias(w,c,v):w['head.bias'][c]+=v
candidate('c35-shirt-midpoint',base,lambda w:bias(w,6,-.15),
          'The improved features may need less of the .8 shirt bias; test the midpoint .65 between the two initial doses.',__file__)
candidate('c36-shirt-half-detail',base,lambda w:bias(w,6,-.3),
          'Combine the successful detail filters with the earlier .5 shirt bias, checking their interaction.',__file__)
candidate('c37-trouser-boundary',base,lambda w:bias(w,1,.5),
          'Trouser predictions are almost perfectly precise but miss examples to dress/shirt; test a .5 class-boundary correction.',__file__)
candidate('c38-sandal-boundary',base,lambda w:bias(w,5,.25),
          'Sandals attract few false positives but lose eight to sneakers; test a modest .25 correction.',__file__)
candidate('c39-boot-boundary',base,lambda w:bias(w,9,-.25),
          'Eight sneakers go to boots versus four reverse errors; test a small reduction in boot preference.',__file__)
candidate('c40-bag-boundary',base,lambda w:bias(w,8,.25),
          'The larger shirt shift takes several bags; test a small bag correction without adding an uncertain handle detector.',__file__)
def conv2_detail(w,channels,amount):
    for c in channels:
        a=w['conv2.weight'][c].clone();w['conv2.weight'][c]=a+amount*(a-a.mean((-1,-2),keepdim=True))
active=[0,1,2,3,4,5,6,7,9,10,11,15]
candidate('c41-second-layer-detail',base,lambda w:conv2_detail(w,active,.1),
          'Extend the successful spatial-contrast idea to active second-layer filters, preserving each input-channel DC gain.',__file__)
candidate('c42-second-layer-smooth',base,lambda w:conv2_detail(w,active,-.1),
          'Opposite-direction control: second-layer features may instead need smoother spatial integration.',__file__)
candidate('c43-local-feature-detail',base,lambda w:conv2_detail(w,[2,11],.25),
          'Concentrate second-layer contrast changes on the two shirt-related channels identified by contribution analysis.',__file__)
def local_readout(w,rows):
    h=w['head.weight'].view(10,16,5,5)
    for c in [0,2,3,4,6]:h[c,:,rows,:]*=1.1
candidate('c44-neck-readout',base,lambda w:local_readout(w,slice(0,2)),
          'Amplify existing learned upper-garment evidence rather than the newly constructed collar detector.',__file__)
candidate('c45-hem-readout',base,lambda w:local_readout(w,slice(3,5)),
          'Test whether existing lower-garment evidence is too weak for dress/top and coat/shirt distinctions.',__file__)
def detail(w,channels,amount):
    for c in channels:
        a=w['conv1.weight'][c].clone();w['conv1.weight'][c]=a+amount*(a-a.mean())
candidate('c46-dark-filter-detail',base,lambda w:detail(w,[0],.25),
          'The darkness-sensitive filter was excluded from the successful edit; test more local contrast while preserving its DC gain.',__file__)
candidate('c47-vertical-detail',base,lambda w:detail(w,[3,4],.25),
          'Isolate vertical-edge filters from the earlier broad edge edit, which did not improve confirmation.',__file__)
def bright_gain(w):
    for c in [2,5,6]:w['conv1.weight'][c]*=1.05;w['conv1.bias'][c]*=1.05
candidate('c48-bright-gain',base,bright_gain,
          'Test a 5% gain shared by the three positive-DC filters to distinguish amplification from contrast redistribution.',__file__)
