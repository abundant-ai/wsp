from lab import *
it=Iteration(61,__file__)
def remove_pocket_readout(s):
    h=s['head.weight'].view(10,16,5,5)
    assert torch.count_nonzero(h[:,4])==1 and float(h[0,4,1,2])==2.
    h[0,4,1,2]=0.
p=it.edit('pocket-after-parity-ablation',remove_pocket_readout,reason='The selected pocket readout36 originally gained only1confirmation/4development examples. The newly selected parity59 changes other features and class-score boundaries, so recheck this earlier component in the actual current model. Remove exactly its sole +2 top readout, retaining all parity weights and mean-logit compensation. This is one component interaction control, not a gain sweep or automatic feature elimination. Select removal only by the unchanged strict natural-confirmation/nonregressing-development rule.')
ref=cached('i59-centered-parity-practice');ix=split_ids('confirm');out=it.probe(p,tag='pocket-ablation-practice',split='all',cache='i59-centered-parity-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='pocket-ablation-development',ids=torch.arange(50000),cache='i59-centered-parity-development',keep=True)
base=diag('i59-centered-parity-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Pocket readout removal in selected parity59 context. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. No strength sweep; current59 activation caches used.')
r=read('research-state.json');r.update(iteration=61,next_iteration=62,incumbent='iter-61.pt',incumbent_hash=sha('iter-61.pt'),updated_unix=time.time(),next='Inspect61 component interaction control; keep selection rule unchanged. Update audits and resumable state. All future probes must use parity59-compatible first-layer caches, including any branch comparison to older candidates, which each need their own matching cache.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes='Five original head bias changes17, plus diagonal-gap first-filter5 half-turn parity and unconditional mean-logit compensation59. Pocket conv2 channel4 remains constructed but its sole top readout is removed in61, so it is now disconnected.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i61-pocket-ablation-practice','development_diagnostic':'i61-pocket-ablation-development','full_current_development_cache':'i61-pocket-ablation-development','compatible_a_cache':'i59-centered-parity-development'},conv1_unchanged=False)
else:r['recent_negative_results'].append(f'61 pocket removal after parity: confirmation{editacc:.4f}, development{devedit:.4f}; rejected, pocket readout retained.')
write('research-state.json',r)
