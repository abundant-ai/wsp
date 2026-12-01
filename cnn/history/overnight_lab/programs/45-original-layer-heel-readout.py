from lab import *

it=Iteration(45,__file__)
def original_layer_readout(s):
    s['head.weight'].view(10,16,5,5)[7,4,3:,3:]=-2.
p=it.edit('original-layer-heel-readout',original_layer_readout,base='i42-disconnected-edge-cavity.pt',reason='Iteration44 heel readout alone gains15 development examples but cannot repay31 examples lost by the consolidation/removed-pocket branch. Transfer the exact same -2 lower-right sneaker readout to the earlier right-edge cavity circuit with unchanged first layer. This controlled representation comparison tests whether avoiding consolidation outweighs the known extra stripe responses; no coefficient or location change.')
ref=cached('i36-pocket-top-practice');control=cached('i42-edge-cavity-practice');ix=split_ids('confirm')
out=it.probe(p,tag='original-layer-heel-practice',split='all',keep=True)
print('PRACTICE_TOTAL',paired(ref,out));print('PRACTICE_READOUT_ONLY',paired(control,out))
it.use_data('development.pt')
control_dev=it.probe('i42-disconnected-edge-cavity.pt',tag='original-layer-cavity-control-development',ids=torch.arange(50000),cache='i02-development-baseline')
dev=it.probe(p,tag='original-layer-heel-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i36-pocket-top-development');print('DEVELOPMENT_BRANCH_COST',paired(base,control_dev));print('DEVELOPMENT_READOUT_ONLY',paired(control_dev,dev));print('DEVELOPMENT_TOTAL',paired(base,dev))
report={}
for name,a,b in [('practice',ref,out),('development',base,dev),('development_readout',control_dev,dev)]:
    old=a['z'].argmax(1);new=b['z'].argmax(1);y=a['y'];changed=old!=new
    report[name]={'changed':int(changed.sum()),'rescues_by_class':torch.bincount(y[changed&(new==y)],minlength=10).tolist(),'regressions_by_class':torch.bincount(y[changed&(old==y)],minlength=10).tolist(),'changed_ids':a['ids'][changed].tolist()}
write('diagnostics/i45-heel-readout-changes.json',report);print('CHANGED_CLASSES',json.dumps({k:{x:v for x,v in d.items() if x!='changed_ids'} for k,d in report.items()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Unchanged heel readout transferred to the original-first-layer circuit. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Known stripe confound measured with a disconnected control. No gain or location sweep.')
r=read('research-state.json');r.update(iteration=45,next_iteration=46,incumbent='iter-45.pt',incumbent_hash=sha('iter-45.pt'),updated_unix=time.time(),next='Inspect original-first-layer heel readout against bounded-darkness branch. Keep readout and representation effects separate; if neither passes, preserve the tradeoff and move to a new mechanism instead of gain tuning. Refresh accepted metadata only if selection changed.');write('research-state.json',r)
