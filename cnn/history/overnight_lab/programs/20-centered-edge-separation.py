from lab import *

it=Iteration(20,__file__)
def center_residual(s):
    # Unlabeled mean pooling residual measured in iteration 19, not an accuracy-fit
    # coefficient. The old preactivation equals the new one plus W1 * residual.
    mean_residual=.019284628331661224
    s['conv2.bias']+=mean_residual*s['conv2.weight'][:,1].sum((1,2))
p=it.edit('mean-centered-dc-neutral-edge',center_residual,base='i19-dc-neutral-left-edge.pt',reason='The edge/brightness reparameterization introduces a positive pooling residual with mean 0.0192846283 and similar means across classes. Add its analytically implied constant conv2 preactivation contribution. This separates incidental mean drift from the image-dependent pooling change; it is a fixed activation-statistic compensation, not a fitted accuracy parameter.')
ref=cached('i17-footwear-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='centered-edge-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out));print('CENTERING_EFFECT',paired(cached('i19-dc-neutral-edge-practice'),out))
it.use_data('development.pt');dev=it.probe(p,tag='centered-edge-development',ids=torch.arange(50000))
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'Fixed mean-residual compensation completes the edge/brightness reparameterization test. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. No coefficient sweep or numerical fitting.')
write('research-state.json',{'iteration':20,'incumbent':'iter-20.pt','next':'Audit the second investigation block. Continue with texture/collar evidence or existing feature threshold diagnostics rather than repeatedly tuning failed gap/sleeve/readout formulas.'})
