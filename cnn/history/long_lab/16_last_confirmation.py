import torch
from lab import run,indices
for name in ['c56-combined-feature-boundary','c57-footwear-half']:
    run(name+'.pt',name+'-confirm','confirm',hypothesis='Final larger practice check before freezing all results.')
run('c58-footwear-strong.pt','c58-footwear-strong-all','all',
    hypothesis='Final full-practice run also checks batch consistency against the earlier screen.')
a=torch.load('diagnostics/c58-footwear-strong-all.pt',weights_only=True)
b=torch.load('diagnostics/c58-footwear-strong-screen.pt',weights_only=True)
ix=indices('screen')
torch.testing.assert_close(a['logits'][ix],b['logits'],rtol=0,atol=1e-5)
ix=indices('confirm')
print('c58_confirm_accuracy',float((a['pred'][ix]==a['y'][ix]).double().mean()*100))
print('c58_confirm_cross_entropy',float(torch.nn.functional.cross_entropy(a['logits'][ix],a['y'][ix])))
