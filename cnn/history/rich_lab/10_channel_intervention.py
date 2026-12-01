"""Temporary causal intervention in an existing feature; no saved weight edit."""
import torch
from lab import probe
hypothesis=('Channel 11 contributes positively to shirt-vs-rival margins and has larger contributions '
            'on correctly classified shirts. Test a 25% channel amplification to see its causal effect '
            'across a fixed balanced 1000-image subset, rather than infer benefit from correlation.')
ids=torch.cat([torch.arange(c*200,c*200+100) for c in range(10)])
probe(name='10-channel11-amplified',indices=ids,intervention={'layer':'conv2','channel':11,'scale':1.25},hypothesis=hypothesis)
base=torch.load('diagnostics/baseline.pt',weights_only=True)
out=torch.load('diagnostics/10-channel11-amplified.pt',weights_only=True)
a=base['pred'][ids]==base['y'][ids];b=out['pred']==out['y']
print('matched_baseline_accuracy',float(a.double().mean()*100),'fixed',int((~a&b).sum()),'regressed',int((a&~b).sum()))
