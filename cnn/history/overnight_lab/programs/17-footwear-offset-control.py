from lab import *

it=Iteration(17,__file__)
def footwear_offset(s):
    s['head.bias'][5]+=.25
    s['head.bias'][9]-=.25
p=it.edit('footwear-offset-control',footwear_offset,reason='Natural development errors show sandal-to-sneaker 307 vs reverse 126, sneaker-to-boot 327 vs reverse 157, and sandal-to-boot 86 vs reverse 26. Apply one fixed quarter-logit sandal increase and boot decrease while leaving sneaker unchanged. This tests the directed footwear confusion pattern without fitting or a bias sweep.')
ref=cached('i16-clothing-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='footwear-offset-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='footwear-offset-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i16-clothing-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'One directed footwear calibration control. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Retain only if confirmation improves without contrary development evidence.')
write('research-state.json',{'iteration':17,'incumbent':'iter-17.pt','next':'Return to feature hypotheses: inspect a downward-edge detector for short sleeve endings in the unused second-layer channel. Keep offset controls distinct from feature learning.'})
