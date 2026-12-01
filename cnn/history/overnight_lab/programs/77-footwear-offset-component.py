from lab import *
it=Iteration(77,__file__)
def remove_footwear_offset_block(s):
    s['head.bias'][5]-=.25;s['head.bias'][9]+=.25
p=it.edit('remove-original-footwear-offset-block',remove_footwear_offset_block,reason='Recheck one existing selected component after the later parity59 feature change, which rescued35sneakers but lost21boots and changed sandal decisions. Remove the complete original17 footwear offset block (sandal+.25,boot-.25), preserving all later mean-logit corrections and other edits. This is one exact component ablation, not a bias-strength sweep or a new fitted calibration. Existing texture/orientation statistics do not justify a new footwear feature.')
ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='footwear-offset-removal-practice',split='all',cache='i59-centered-parity-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');base=diag('i59-centered-parity-development');dev=it.probe(p,tag='footwear-offset-removal-development',ids=torch.arange(50000),cache='i59-centered-parity-development',keep=True)
print('DEVELOPMENT_PAIRED',paired(base,dev));report={}
for name,a,b in [('practice',ref,out),('development',base,dev)]:
    y=a['y'];old=a['z'].argmax(1);new=b['z'].argmax(1);resc=(old!=y)&(new==y);reg=(old==y)&(new!=y)
    report[name]={'rescues_by_class':torch.bincount(y[resc],minlength=10).tolist(),'regressions_by_class':torch.bincount(y[reg],minlength=10).tolist(),'changed_transitions':torch.bincount(10*old[old!=new]+new[old!=new],minlength=100).view(10,10).tolist()}
write('diagnostics/i77-footwear-offset-component.json',report);print('FOOTWEAR_OFFSET_COMPONENT',json.dumps({k:{a:b for a,b in v.items() if a!='changed_transitions'} for k,v in report.items()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Exact removal of original17 footwear offset block after laterparity59. Confirmation{baseacc:.4f}->{editacc:.4f};development{devbase:.4f}->{devedit:.4f}. No bias-level search.')
r=read('research-state.json');r.update(iteration=77,next_iteration=78,incumbent='iter-77.pt',incumbent_hash=sha('iter-77.pt'),updated_unix=time.time(),next='Inspect77 existing footwear-offset component after parity. This exact reversal either passes natural selection or the originalblock remains; do not sweep offsets.76d confirms hard sandal/sneaker orientation fractions.6756/.6765 nearlyequal, with brightness/density confounding the earlierrawdifference; no lacefeature. Audit and cache refresh due.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Original17 sandal+.25/boot-.25 offset block removed by77; latermean-logit corrections retained.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i77-footwear-offset-removal-practice','development_diagnostic':'i77-footwear-offset-removal-development','full_current_development_cache':'i77-footwear-offset-removal-development','compatible_a_cache':'i59-centered-parity-development'},uncertainty='Adaptive component recheck on reused confirmation/development. Final/reference evaluation remains sealed.')
else:r['recent_negative_results'].append(f'77 complete footwear-offset removal: confirmation{editacc:.4f},development{devedit:.4f}; rejected.')
write('research-state.json',r)
