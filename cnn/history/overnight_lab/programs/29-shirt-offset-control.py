from lab import *

it=Iteration(29,__file__)
def shirt_offset(s):s['head.bias'][6]+=.25
p=it.edit('shirt-offset-control',shirt_offset,reason='After the retained clothing/footwear offsets, development predicts only 4,445 shirts for 5,000 true shirts (practice: 364 for 400). Shirt-to-top 780 vs reverse 477 and shirt-to-pullover 789 vs reverse 500 account for most of the deficit; coat/shirt errors are nearly balanced. Test one conservative +0.25 shirt offset. This is an explicitly manual calibration control, not feature learning or a numerical bias search.')
ref=cached('i17-footwear-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='shirt-offset-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='shirt-offset-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'One quarter-logit shirt calibration control, motivated by the remaining directed errors. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Retain only if both feedback criteria agree.')
write('research-state.json',{'iteration':29,'incumbent':'iter-29.pt','next':'Refresh the remaining-error diagnosis around the selected incumbent. Keep reporting calibration separately from the unselected hand-programmed feature circuits.'})
