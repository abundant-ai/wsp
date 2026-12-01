from lab import *

it=Iteration(24,__file__)
candidate='i23-current-consolidation.pt'
ref=cached('i17-footwear-offset-practice');out=cached('i23-current-consolidation-practice');ix=split_ids('confirm')
it.use_data('development.pt')
dev=it.probe(candidate,tag='current-consolidation-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(candidate if editacc>baseacc and devedit>=devbase else it.base,f'Confirm the consolidation-only branch under the current offsets, using its already logged practice observations. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. The fine texture detector still responds to logos and zigzags, so no redundant texture readout was tested.')
write('research-state.json',{'iteration':24,'incumbent':'iter-24.pt','next':'Return to collar/shape or existing-feature threshold mechanisms. Fine microtexture did not resolve the prior printed-garment confounds; do not repeat a texture-gain sweep.'})
