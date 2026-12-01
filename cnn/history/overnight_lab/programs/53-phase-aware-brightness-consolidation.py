from lab import *
it=Iteration(53,__file__)
mean_a=cached('i02-development-baseline')['a'].mean(0)
compact=Path('diagnostics/replay-inputs/i53-mean-a.pt')
assert not compact.exists()
torch.save({'mean_a':mean_a},compact);write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'original_cache_hash':sha('cache/i02-development-baseline.pt'),'derivation':'Exact unconditional initial development a.mean(0); no label fitting.'})
def phase_consolidation(s):
    w=s['conv1.weight'][:,0];dc=w.sum((1,2));yy,xx=torch.meshgrid(torch.arange(-1,2,dtype=w.dtype),torch.arange(-1,2,dtype=w.dtype),indexing='ij')
    ratio=dc[2]/dc[3];dx=float(((w[2]*xx).sum()/dc[2]-(w[3]*xx).sum()/dc[3])/2);dy=float(((w[2]*yy).sum()/dc[2]-(w[3]*yy).sum()/dc[3])/2)
    assert 0<dx<1 and -1<dy<0
    old=s['conv2.weight'][:,2].clone();moved=torch.zeros_like(old)
    # A2(r,c) approximates ratio*A3(r+dy,c+dx)+constant.
    # Transport consumer taps accordingly; clamp mass at support boundaries.
    # This retains the fixed3x3 kernel and exact DC mass up to float rounding.
    for row in range(3):
        for col in range(3):
            for dr,wy in [(0,1+dy),(-1,-dy)]:
                for dcol,wx in [(0,1-dx),(1,dx)]:
                    moved[:,max(0,row+dr),min(2,col+dcol)]+=old[:,row,col]*wy*wx
    lost=F.conv2d(mean_a[None,2:3],old[:,None]);replacement=ratio*F.conv2d(mean_a[None,3:4],moved[:,None])
    s['conv2.weight'][:,3]+=ratio*moved
    s['conv2.bias']+=(lost-replacement).mean((0,2,3))
    s['conv2.weight'][:,2].zero_()
p=it.edit('phase-aware-brightness-consolidation',phase_consolidation,reason='First brightness2 centroid lies0.51525input pixels right and0.06066up relative to3. Fixed bilinear shift derived from kernel moments reduces cached pooled reconstruction RMS0.08569->0.07743. Transfer its conv2 consumers to3 with stride2-adjusted displacement, clamp transported mass at fixed3x3 support edges, preserve DC mass and unconditional mean preactivation. No displacement/gain fit or sweep; natural selection must account for pooling and boundary errors. Pocket4 is unchanged because it has no input2 consumer.')
s=state(it.base);t=state(p)
before=F.conv2d(mean_a[None],s['conv2.weight'],s['conv2.bias']).mean((0,2,3));after=F.conv2d(mean_a[None],t['conv2.weight'],t['conv2.bias']).mean((0,2,3))
print('MEAN_PREACTIVATION_MAX_ERROR',float((before-after).abs().max()))
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm');out=it.probe(p,tag='phase-consolidation-practice',split='all',cache='i36-pocket-top-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='phase-consolidation-development',ids=torch.arange(50000),cache='i02-development-baseline',keep=True)
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Weight-centroid-derived brightness consolidation with fixed kernel support and mean-preactivation preservation. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. No fitted or swept displacement.')
r=read('research-state.json');r.update(iteration=53,next_iteration=54,incumbent='iter-53.pt',incumbent_hash=sha('iter-53.pt'),updated_unix=time.time(),next='Inspect53 full-model cost versus selected36 and old mean-only37. If phase-aware capacity cost is reduced, the previously explicit bounded-dark heel circuit may be transplanted unchanged; otherwise close phase-consolidation branch. No displacement/gain sweep. Formula audit needs i53 compact mean_a binding support.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes=r['accepted_changes']+' First-layer2 consumers consolidated into3 using weight-centroid transport and unconditional mean-preactivation preservation.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i53-phase-consolidation-practice','development_diagnostic':'i53-phase-consolidation-development','full_current_development_cache':'i53-phase-consolidation-development','compatible_initial_a_cache':'i02-development-baseline'})
else:r['recent_negative_results'].append(f'53 phase-aware brightness consolidation: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
