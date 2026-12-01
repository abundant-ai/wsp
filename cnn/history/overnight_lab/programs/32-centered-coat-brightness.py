from lab import *

it=Iteration(32,__file__)
def coat_brightness(s):
    # Exact logged zero-input logits from iteration 31, not a regression fit.
    other_zero=torch.tensor([-.8802538514137268,-1.429910659790039,-1.1071444749832153,-1.4049421548843384]).mean()
    contrast=-3.586890697479248-other_zero
    gain=.25*contrast
    # Unlabeled feature centering within the prespecified clothing classes;
    # this is the development activation mean, not an accuracy-selected threshold.
    anchor=.676909863948822
    s['head.weight'].view(10,16,5,5)[4,4,1:4,2]=gain/(3*anchor)
    s['head.bias'][4]-=gain
p=it.edit('centered-coat-brightness',coat_brightness,base='i31-disconnected-body-brightness.pt',reason='Partially replace the coat-vs-other-clothing zero-input bias contrast with an explicit body-brightness term. Fixed strength 1/4; center at the measured development clothing brightness mean so the average clothing coat logit is preserved. This targets the observed brightness-dependent coat/shirt boundary without fitting scaling residuals or reliability curves.')
ref=cached('i17-footwear-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='coat-brightness-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
other=[c for c in range(10) if c!=4];print('OTHER_LOGIT_MAX',float((out['z'][:,other]-ref['z'][:,other]).abs().max()))
for name,scale in [('dim',.75),('bright',1.25)]:
    moved=it.probe(p,tag=f'coat-brightness-{name}',split='all',transform=lambda x,s=scale:x*s)
    print('VIEW_PAIRED',name,paired(diag(f'i30-{name}-current'),moved))
it.use_data('development.pt');dev=it.probe(p,tag='coat-brightness-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'One centered, fixed-strength coat brightness correction. Natural confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Brightness views test the mechanism; only natural feedback selects the incumbent.')
write('research-state.json',{'iteration':32,'incumbent':'iter-32.pt','next':'Assess natural accuracy and whether coat/shirt brightness sensitivity narrowed. Do not tune the strength by a numerical sweep; distinguish causal invariance from classification utility.'})
