from lab import *

it=Iteration(19,__file__)
def separate_dc(s):
    # Change basis before pooling, compensate the following linear layer.
    # This would be exact with linear, pointwise hidden activations. Here its only
    # intended behavioral effects arise from ReLU and max-pool noncommutativity.
    ratio=s['conv1.weight'][1].sum()/s['conv1.weight'][3].sum()
    s['conv1.weight'][1]-=ratio*s['conv1.weight'][3]
    s['conv1.bias'][1]-=ratio*s['conv1.bias'][3]
    s['conv2.weight'][:,3]+=ratio*s['conv2.weight'][:,1]
p=it.edit('dc-neutral-left-edge',separate_dc,reason='First-layer channel 1 is an oriented edge filter with a negative uniform-brightness gain; max pooling can therefore mix edge strength with local darkness. Algebraically remove its brightness component using channel 3, and compensate channel-3 connections in conv2. No fitting: the ratio is the exact kernel DC-gain ratio. Test whether pooling on the separated edge response helps natural errors.')
ref=cached('i17-footwear-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='dc-neutral-edge-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
old=state(it.base);ratio=old['conv1.weight'][1].sum()/old['conv1.weight'][3].sum()
residual=ref['a'][:,1]-(out['a'][:,1]+ratio*out['a'][:,3])
print('POOLING_RESIDUAL',json.dumps({'dc_ratio':float(ratio),'mean':float(residual.mean()),'rms':float(residual.square().mean().sqrt()),'class_means':[float(residual[ref['y']==c].mean()) for c in range(10)]}))
it.use_data('development.pt');dev=it.probe(p,tag='dc-neutral-edge-development',ids=torch.arange(50000))
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'Analytic edge/brightness change of basis across first pooling, with downstream compensation. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. This tests a pooling computation, not a new fitted feature.')
write('research-state.json',{'iteration':19,'incumbent':'iter-19.pt','next':'Assess edge/brightness separation and its pooling residual. Preserve the negative sleeve result: class selectivity did not translate into useful evidence on hard examples.'})
