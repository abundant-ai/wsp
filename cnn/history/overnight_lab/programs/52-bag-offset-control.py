from lab import *
it=Iteration(52,__file__)
def bag_offset(s):
    s['head.bias'][8]-=.25
p=it.edit('bag-offset-control',bag_offset,reason='Natural bag errors include printed clothing misclassified as bags; the available handle feature is mostly absent on missed bags and cannot supply a reliable new readout. Development has380 false bags versus233 missed bags; practice27 versus11. Test one modest -0.25 bag intercept, the same hand-authored magnitude used in earlier class-offset controls. Counts alone do not establish calibration or usefulness; this is one explicit control, with no magnitude sweep, regression, or fitted coefficient. Require strict confirmation gain and nonregressing development.')
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm')
out=it.probe(p,tag='bag-offset-practice',split='all',cache='i36-pocket-top-practice')
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='bag-offset-development',ids=torch.arange(50000),cache='i50-pocket-footwear-development')
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One fixed bag-intercept control -0.25; no handle feature added. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. No coefficient search.')
r=read('research-state.json');r.update(iteration=52,next_iteration=53,incumbent='iter-52.pt',incumbent_hash=sha('iter-52.pt'),updated_unix=time.time(),next='Inspect the fixed bag-offset control and its changed examples. Do not sweep offset magnitudes. If selected, conv1 and conv2 remain unchanged so existing A/B caches are valid, but use52 diagnostics for current logits.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Bag head bias -0.25 from iteration52.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_activation_cache':'i36-pocket-top-practice','practice_diagnostic':'i52-bag-offset-practice','development_activation_cache':'i50-pocket-footwear-development','development_diagnostic':'i52-bag-offset-development','compatible_initial_a_cache':'i02-development-baseline'},conv1_unchanged=True)
else:r['recent_negative_results'].append(f'52 fixed bag bias -0.25: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
