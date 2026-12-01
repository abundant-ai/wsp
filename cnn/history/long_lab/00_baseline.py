"""Starting measurements, with no weight edits or prescribed diagnosis."""
import torch
from lab import run,state,indices
run('initial.pt','baseline','all',hypothesis='Measure the fresh checkpoint and store activations.')
d=torch.load('diagnostics/baseline.pt',weights_only=True)
for split in ['screen','confirm','all']:
    ix=indices(split);ix=torch.arange(2000) if ix is None else ix
    y=d['y'][ix];p=d['pred'][ix];z=d['logits'][ix]
    print(split,'accuracy',float((y==p).double().mean()*100),'confusion',torch.bincount(y*10+p,minlength=100).view(10,10).tolist())
print('conv1 kernels',state()['conv1.weight'].tolist())
print('conv1 biases',state()['conv1.bias'].tolist())
print('conv2 zero fractions',(d['conv2']==0).float().mean((0,2,3)).tolist())
for c in range(10):
    z=d['logits'];other=z.clone();other[:,c]=-torch.inf
    margin=z[:,c]-other.max(1).values
    print('class',c,'true margin quantiles',torch.quantile(margin[d['y']==c],torch.tensor([.1,.25,.5,.75,.9])).tolist())
