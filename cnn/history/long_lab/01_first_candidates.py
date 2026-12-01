"""Nine explicitly authored starting hypotheses; no result-driven parameter loop."""
import torch
from lab import candidate

def bias(w,updates):
    for c,v in updates.items():w['head.bias'][c]+=v

candidate('c01-shirt-half','initial.pt',lambda w:bias(w,{6:.5}),
          'Shirts have 32.5% recall and median margin -.426; test a +.5 boundary correction.',__file__)
candidate('c02-shirt-strong','initial.pt',lambda w:bias(w,{6:.8}),
          'A stronger predeclared shirt dose tests whether the large underprediction requires more than .5 logits.',__file__)
candidate('c03-coat-down','initial.pt',lambda w:bias(w,{4:-.3}),
          'Coats receive 252 predictions for 200 examples, including 50 shirts and 28 pullovers; reduce their bias .3.',__file__)
candidate('c04-dress-down','initial.pt',lambda w:bias(w,{3:-.3}),
          'Dresses attract 21 T-shirts and are overpredicted; reduce dress bias .3, independently of shirt changes.',__file__)
candidate('c05-joint-boundaries','initial.pt',lambda w:bias(w,{6:.5,4:-.2,3:-.2}),
          'Combine the major imbalance directions at conservative strengths: shirts +.5, coats/dresses -.2.',__file__)

def smooth_head(w):
    a=w['head.weight'].view(10,16,5,5)
    for c in [0,1,2,3,4,6]:
        old=a[c].clone()
        smooth=torch.nn.functional.avg_pool2d(old[:,None],3,stride=1,padding=1,count_include_pad=False)[:,0]
        a[c]=.85*old+.15*smooth
candidate('c06-head-smooth','initial.pt',smooth_head,
          'Early spatial readout may be sensitive to one-cell placement; blend 15% local averaging for apparel readouts.',__file__)

def smooth_bright(w):
    for c in [2,5,6]:
        a=w['conv1.weight'][c].clone();w['conv1.weight'][c]=.75*a+.25*a.mean()
candidate('c07-bright-denoise','initial.pt',smooth_bright,
          'Filters 2,5,6 carry strong positive DC gain with irregular coefficients; remove 25% of their residual variation.',__file__)

def vertical_edges(w):
    for c in [3,4]:
        a=w['conv1.weight'][c].clone();w['conv1.weight'][c]=.75*a+.25*a.mean(-2,keepdim=True)
candidate('c08-vertical-coherence','initial.pt',vertical_edges,
          'Filters 3 and 4 resemble vertical edges; share a quarter of their coefficients along rows, preserving total gain.',__file__)

def partial_mirror(w):
    a=w['head.weight'].view(10,16,5,5)
    for c in [0,1,2,3,4,6]:
        old=a[c].clone();a[c]=.75*old+.25*old.flip(-1)
candidate('c09-partial-mirror','initial.pt',partial_mirror,
          'Test a weak bilateral prior in apparel spatial readouts; oriented features may make this harmful.',__file__)
