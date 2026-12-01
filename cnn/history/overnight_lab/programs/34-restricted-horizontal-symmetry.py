from lab import *

it=Iteration(34,__file__)
mean_b=cached('i02-development-baseline')['b'].mean(0)
# Preserve the exact statistical input independently of bulky activation caches.
compact=Path('diagnostics/replay-inputs/i34-mean-b.pt')
if compact.exists():raise ValueError('Immutable derived input exists')
torch.save({'mean_b':mean_b},compact)
write(str(compact)+'.json',{'artifact_hash':sha(compact),'source_hash':sha(__file__),'original_cache_hash':sha('cache/i02-development-baseline.pt'),'derivation':'Unconditional exact initial development b.mean(0); no model fitting or candidate selection.'})
def symmetric_readout(s):
    old=s['head.weight'].view(10,16,5,5).clone();new=old.clone()
    for c in [0,2,3,4,6]:
        for k in [3,11]:new[c,k]=(old[c,k]+old[c,k].flip(-1))/2
    s['head.weight']=new.flatten(1)
    s['head.bias']+=((old-new)*mean_b).sum((1,2,3))
p=it.edit('restricted-horizontal-symmetry',symmetric_readout,reason='Channels3/11 are approximately reflection-equivariant under both ordinary and receptive-field-aligned reflection, while many other channels are oriented. Remove only their clothing readout left/right antisymmetric component using exact averaging; preserve each mean development logit to separate symmetry from offsets. All other channels and footwear/bag/trouser rows stay unchanged. No strength sweep.')
ref=cached('i17-footwear-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='symmetric-readout-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
mir=it.probe(p,tag='symmetric-readout-mirror',split='all',transform=lambda x:x.flip(-1))
original=cached('i04-mirror-practice');mirrorref={**original,'z':original['z']+(state(it.base)['head.bias']-state('initial.pt')['head.bias'])}
print('MIRROR_PAIRED',paired(mirrorref,mir))
# Restricted clothing margin change under reflection, unaffected by shoe collapse.
clothing=[0,2,3,4,6];mask=torch.isin(ref['y'],torch.tensor(clothing))
for name,nat,mirror in [('baseline',ref,mirrorref),('candidate',out,mir)]:
    d=mirror['z'][:,clothing]-nat['z'][:,clothing];d-=d.mean(1,keepdim=True)
    print('CLOTHING_REFLECTION_MARGIN_RMS',name,float(d[mask].square().mean().sqrt()))
it.use_data('development.pt');dev=it.probe(p,tag='symmetric-readout-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'Restricted mean-preserving horizontal symmetry projection. Natural confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Reflection tests mechanism; natural data select.')
write('research-state.json',{'iteration':34,'incumbent':'iter-34.pt','next':'Assess restricted symmetry results and paired errors. Preserve compact mean-b replay input. Do not sweep strengths or automatically select feature channels.'})
