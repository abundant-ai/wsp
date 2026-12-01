from lab import *

it=Iteration(13,__file__)
mean_b=cached('i02-development-baseline')['b'].mean(0)
def smooth_vertical(s):
    old=s['head.weight'].view(10,16,5,5).clone()
    p=F.pad(old,(0,0,1,1),mode='replicate')
    new=.75*old+.125*p[:,:,:5]+.125*p[:,:,2:]
    s['head.weight']=new.flatten(1)
    # Preserve the mean logit at the unconditional development activation map;
    # this separates spatial smoothing from an incidental class-offset edit.
    s['head.bias']+=((old-new)*mean_b).sum((1,2,3))
p=it.edit('vertical-readout-smoothing',smooth_vertical,reason='Single-pixel vertical shifts cause much larger clothing errors than horizontal shifts, with pullover/coat decisions strongly reversing. Apply one fixed vertical nearest-neighbor averaging formula to head maps (0.75 center, 0.125 each neighbor), preserving mean logits through algebraic bias compensation. This tests sensitivity to spatially sharp readout weights, not an exact image-shift ensemble.')
ref=cached('i03-coat-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='vertical-smooth-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
for name,dy in [('up',-1),('down',1)]:
    def shift(x,dy=dy):return F.pad(x,(1,1,1,1))[:,:,1-dy:29-dy,1:29]
    moved=it.probe(p,tag=f'vertical-smooth-{name}',split='all',transform=shift)
    print('SHIFT_PAIRED',name,paired(diag(f'i12-shift-{name}'),moved))
it.use_data('development.pt');dev=it.probe(p,tag='vertical-smooth-development',ids=torch.arange(50000),cache='i02-development-baseline')
print('DEVELOPMENT_PAIRED',paired(diag('i03-coat-offset-development'),dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy']
it.finish(p if editacc>baseacc else it.base,f'Mean-preserving vertical head smoothing tested on natural images and both one-pixel vertical shifts. Natural confirmation {baseacc:.4f} -> {editacc:.4f}; candidate choice uses natural confirmation, while shift results test the stated mechanism.')
write('research-state.json',{'iteration':13,'incumbent':'iter-13.pt','next':'Determine whether position sensitivity belongs mainly to spatial head roughness or earlier pooling/feature thresholds, then inspect the remaining clothing errors.'})
