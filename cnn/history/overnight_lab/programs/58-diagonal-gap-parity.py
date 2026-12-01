from lab import *
it=Iteration(58,__file__)
def diagonal_gap_parity(s):
    w=s['conv1.weight'][5].clone()
    s['conv1.weight'][5]=(w+torch.rot90(w,2,(-2,-1)))/2
p=it.edit('diagonal-gap-parity',diagonal_gap_parity,reason='Atlas57d shows first-layer5 responds to anti-diagonal bright corners around dark strap/garment openings, as well as print junctions. Its learned kernel contains a180-degree-odd component with x moment-0.39735 despite this paired-corner motif. Apply one full180-degree parity projection: average with its half-turn, preserving anti-diagonal orientation and total DC gain while removing first spatial moments. Bias and all consumers remain unchanged. This may remove useful directional edge response, so natural selection must decide. No rotation/strength sweep, fitting or first-layer ablation.')
s=state(it.base);t=state(p);old=s['conv1.weight'][5,0];new=t['conv1.weight'][5,0];yy,xx=torch.meshgrid(torch.arange(-1,2,dtype=old.dtype),torch.arange(-1,2,dtype=old.dtype),indexing='ij')
print('PARITY_TENSOR_CHANGE',json.dumps({'old_kernel':old.tolist(),'new_kernel':new.tolist(),'dc_difference':float(new.sum()-old.sum()),'old_moments':[float((old*yy).sum()),float((old*xx).sum())],'new_moments':[float((new*yy).sum()),float((new*xx).sum())],'removed_norm_fraction':float((new-old).norm()/old.norm())}))
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm');out=it.probe(p,tag='diagonal-parity-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='diagonal-parity-development',ids=torch.arange(50000),keep=True)
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
y=dev['y'];op=base['z'].argmax(1);np=dev['z'].argmax(1);print('DEVELOPMENT_CLASS_CHANGES',json.dumps({'rescues':torch.bincount(y[(op!=y)&(np==y)],minlength=10).tolist(),'regressions':torch.bincount(y[(op==y)&(np!=y)],minlength=10).tolist()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One180-degree parity projection on first-layer diagonal-gap5. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. No stale first-layer activation cache used.')
r=read('research-state.json');r.update(iteration=58,next_iteration=59,incumbent='iter-58.pt',incumbent_hash=sha('iter-58.pt'),updated_unix=time.time(),next='Inspect58 parity projection and changed classes. Do not sweep projection strengths or rotate other filters by accuracy. If selected, first-layer5 changed and initial A caches are invalid; use58 practice/development caches. If rejected, selected36 remains and initial A stays valid.')
r['recent_negative_results'].append('57e fixed0.5 per-cell heel cap leaves all19development rescues unchanged but affects only7/17 regressions; no changed practice endpoint affected. Upper bound within unchanged branch is9net development readout gain, before any new capacity cost. No cap candidate authored.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' First-layer diagonal-gap5 averaged with its180-degree rotation, bias unchanged.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i58-diagonal-parity-practice','development_diagnostic':'i58-diagonal-parity-development','full_current_development_cache':'i58-diagonal-parity-development','compatible_a_cache':'i58-diagonal-parity-development'},conv1_unchanged=False)
else:r['recent_negative_results'].append(f'58 diagonal-gap parity: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
