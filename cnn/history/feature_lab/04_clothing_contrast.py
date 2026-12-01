from common import *
sets=data();s=load('input/base.pt');directions=load('directions03.pt')
# Change mechanism family rather than sweep a failing shoe coefficient.
# Strongest clothing contrast in diagnosis was coat/shirt. Test it alone, then
# a coherent three-way clothing margin update on a separate exploratory branch.
coat=add_pair(s,directions['4-6'],.5)
evaluate('04-coat-shirt',coat,sets,
 'Constrained distributed coat/shirt contrast: diagnosis means +.286/-.274 before constraints. Half-logit-RMS explicit margin intervention, no requirement that channels have a visual label.',__file__)
clothes=add_pair(coat,directions['2-6'],.5)
clothes=add_pair(clothes,directions['0-6'],.5)
evaluate('04-joint-clothing',clothes,sets,
 'Joint top/shirt, pullover/shirt and coat/shirt boundary corrections. Three coordinated rank-one head changes using the same predeclared 0.5-logit-RMS scale. This branch may regress relative to its parent.',__file__)
# Inspect feature distribution and second-convolution nonlinear structure;
# collect a reproducible 4096-image prefix of the derivation split, no holdout.
from model import load as load_model
m=load_model('input/base.pt').cuda();raw=load('input/development.pt');ids=load('input/split.pt')['derive'][:4096]
p=[];patches=[];features=[];z=[]
for ix in ids.split(256):
    x=raw['x'][ix].cuda();a=F.max_pool2d(F.relu(m.conv1(x)),2)
    pre=m.conv2(a);b=F.max_pool2d(F.relu(pre),2)
    p.append(pre.cpu());patches.append(a.cpu());features.append(b.cpu());z.append(m.head(b.flatten(1)).cpu())
torch.save({'pre':torch.cat(p),'a':torch.cat(patches),'b':torch.cat(features),'z':torch.cat(z),'y':raw['y'][ids],'ids':ids},'conv-diagnostics04.pt')
print('CONV_DIAG_SAVED',len(ids),flush=True)
