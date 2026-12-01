from lab import *
it=Iteration(79,__file__)
def remove_clothing_offset_block(s):
    s['head.bias'][2]-=.25;s['head.bias'][3]+=.25
p=it.edit('remove-original-clothing-offset-block',remove_clothing_offset_block,reason='The selected parity59 edit changed coat/pullover/shirt decisions substantially while preserving unconditional class-score means. Recheck the earlier16 clothing offset block as one exact component: remove pullover+.25 and dress-.25, retaining originalcoat-.5, footwear17, pocket36, parity59 and its mean correction. This measures whether the earlier calibration remains useful in the final composition. No bias-strength sweep, no class-frequency fitting, and no claim that all later edits invalidate prior ones.')
ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='clothing-offset-removal-practice',split='all',cache='i59-centered-parity-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');base=diag('i59-centered-parity-development');dev=it.probe(p,tag='clothing-offset-removal-development',ids=torch.arange(50000),cache='i59-centered-parity-development',keep=True)
print('DEVELOPMENT_PAIRED',paired(base,dev));report={}
for name,a,b in [('practice',ref,out),('development',base,dev)]:
    y=a['y'];old=a['z'].argmax(1);new=b['z'].argmax(1);resc=(old!=y)&(new==y);reg=(old==y)&(new!=y)
    report[name]={'rescues_by_class':torch.bincount(y[resc],minlength=10).tolist(),'regressions_by_class':torch.bincount(y[reg],minlength=10).tolist(),'changed_transitions':torch.bincount(10*old[old!=new]+new[old!=new],minlength=100).view(10,10).tolist()}
write('diagnostics/i79-clothing-offset-component.json',report);print('CLOTHING_OFFSET_COMPONENT',json.dumps({k:{a:b for a,b in v.items() if a!='changed_transitions'} for k,v in report.items()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Exact removal of original16 clothing offset block after laterparity59. Confirmation{baseacc:.4f}->{editacc:.4f};development{devbase:.4f}->{devedit:.4f}. No bias-level search.')
r=read('research-state.json');r.update(iteration=79,next_iteration=80,incumbent='iter-79.pt',incumbent_hash=sha('iter-79.pt'),updated_unix=time.time(),next='Inspect79 exact existing clothing-offset component after parity. Keep or remove this whole originalblock only under the established natural rule; do not sweep bias levels.78 horizontal consensus loses216development/25confirmation after mean restoration, so no horizontal smoothing edit is supported. Continue new mechanistic investigation after the component result.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' Original16 pullover+.25/dress-.25 offset block removed by79; latermean-logit corrections retained.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i79-clothing-offset-removal-practice','development_diagnostic':'i79-clothing-offset-removal-development','full_current_development_cache':'i79-clothing-offset-removal-development','compatible_a_cache':'i59-centered-parity-development'},uncertainty='Adaptive component recheck on reused confirmation/development. Final/reference evaluation remains sealed.')
    r.pop('descriptive_paired_uncertainty',None)
else:r['recent_negative_results'].append(f'79 complete clothing-offset removal: confirmation{editacc:.4f},development{devedit:.4f}; rejected.')
write('research-state.json',r)
