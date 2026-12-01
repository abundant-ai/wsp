from lab import *

it=Iteration(37,__file__)
mean_a=cached('i02-development-baseline')['a'].mean(0)
compact=Path('diagnostics/replay-inputs/i37-mean-a.pt')
if compact.exists():raise ValueError('Immutable derived input exists')
torch.save({'mean_a':mean_a},compact)
write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'original_cache_hash':sha('cache/i02-development-baseline.pt'),'derivation':'Exact unconditional initial development a.mean(0); no labels or model fitting.'})
def centered_consolidation(s):
    dc=s['conv1.weight'].sum((1,2,3));ratio=dc[2]/dc[3]
    offset=s['conv1.bias'][2]-ratio*s['conv1.bias'][3]
    old=s['conv2.weight'][:,2].clone()
    # Constant-field algebra, followed by exact mean-preactivation correction.
    # Spatial averaging is required because the architecture allows one bias/channel.
    residual=mean_a[2]-ratio*mean_a[3]-offset
    correction=F.conv2d(residual[None,None],old[:,None]).mean((0,2,3))
    s['conv2.weight'][:,3]+=ratio*old
    s['conv2.bias']+=offset*old.sum((1,2))+correction
    s['conv2.weight'][:,2].zero_()
p=it.edit('mean-centered-brightness-consolidation',centered_consolidation,reason='Earlier DC-matched channel2->3 consolidation lost a small number of natural examples and left a nonzero mean activation residual. Add the exact unconditional mean conv2 preactivation residual to each conv2 bias, averaged over valid spatial positions. This is algebraic moment preservation, not regression or accuracy fitting. Current selected pocket feature is preserved because it has zero input2 weight. The resulting unused first-layer channel could support later fine features if preservation succeeds.')
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm')
out=it.probe(p,tag='centered-consolidation-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='centered-consolidation-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
s=state(it.base);t=state(p);dc=s['conv1.weight'].sum((1,2,3));r=dc[2]/dc[3];off=s['conv1.bias'][2]-r*s['conv1.bias'][3];res=mean_a[2]-r*mean_a[3]-off;corr=F.conv2d(res[None,None],s['conv2.weight'][:,2:3]).mean((0,2,3))
print('MOMENT_CORRECTION',json.dumps({'mean_a_residual':float(res.mean()),'conv2_bias_correction':corr.tolist(),'pocket_kernel_unchanged':torch.equal(s['conv2.weight'][4],t['conv2.weight'][4]),'pocket_bias_unchanged':torch.equal(s['conv2.bias'][4],t['conv2.bias'][4]),'head_unchanged':torch.equal(s['head.weight'],t['head.weight'])}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'Mean-preactivation-preserving brightness consolidation. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. The prior uncentered consolidation was measured before the new pocket readout, so it is context rather than an exact contemporaneous control.')
write('research-state.json',{'iteration':37,'incumbent':'iter-37.pt','next':'Inspect whether mean-preactivation preservation overcomes consolidation damage. No coefficient fitting or sweep. Existing selected pocket gain is tiny and its changed images include both necklines and printed patterns.'})
