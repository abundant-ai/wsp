from lab import *

it=Iteration(22,__file__)
def shirt_texture(s):
    s['head.weight'].view(10,16,5,5)[6,4,1:4,1:4]=4/9
p=it.edit('shirt-interior-texture',shirt_texture,base='i21-disconnected-diagonal-texture.pt',reason='The diagnostic captures printed fabric, with about twice the interior response on shirt-as-coat cases as on correct coats, but overlapping tails and printed-top confounds. Test one modest readout: four times the mean interior texture adds at most a few tenths of a logit on typical strong examples. This is a hand-authored incremental-evidence hypothesis, not a claim that texture uniquely identifies shirts.')
ref=cached('i17-footwear-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='shirt-texture-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='shirt-texture-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'Single interior-texture shirt readout. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Require both confirmation improvement and no development regression; no coefficient sweep.')
write('research-state.json',{'iteration':22,'incumbent':'iter-22.pt','next':'Inspect feature rescues/regressions to determine whether local texture adds useful evidence or merely shifts ambiguous printed garments.'})
