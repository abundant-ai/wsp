from lab import *

it=Iteration(16,__file__)
def clothing_offset(s):
    s['head.bias'][2]+=.25
    s['head.bias'][3]-=.25
p=it.edit('clothing-offset-control',clothing_offset,reason='Return to natural errors after positional diagnostics. With the coat correction, development predicts 4,598 pullovers and 5,466 dresses for 5,000 each. Top-to-dress errors (311) exceed dress-to-top (107), while pullover-to-coat (701) exceeds coat-to-pullover (362). A single conservative quarter-logit adjustment raises pullover and lowers dress. This is a manually specified calibration control, not a new feature or fitted bias vector.')
ref=cached('i03-coat-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='clothing-offset-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='clothing-offset-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i03-coat-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy']
devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Manually specified pullover +0.25 / dress -0.25 calibration control. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Require improved confirmation and no contrary development change before retaining it.')
write('research-state.json',{'iteration':16,'incumbent':'iter-16.pt','next':'Inspect calibration outcome and remaining footwear asymmetry; retain causal feature work separately from class-offset controls.'})
