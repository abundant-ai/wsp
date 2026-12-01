from lab import *

it=Iteration(6,__file__)
def readout(s):
    h=s['head.weight'].view(10,16,5,5)
    h[1,4,2:5,2]=2/3
    s['head.bias'][1]-=.3
p=it.edit('trouser-gap',readout,base='i05-disconnected-edge-density.pt',reason='The disconnected detail feature primarily detects lower central trouser edges/gap rather than shirt seams: lower-center activation about .73 for trousers, .22 for dresses. A fixed gain 2 on the average of the bottom three center cells, with -0.3 offset, gives positive evidence for a sustained inner-leg feature and approximately neutral evidence for dresses. No coefficient fitting.')
out=it.probe(p,tag='trouser-gap-practice',split='all',keep=True)
ref=cached('i03-coat-offset-practice');ix=split_ids('confirm')
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt')
dev=it.probe(p,tag='trouser-gap-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i03-coat-offset-development')
print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy']
it.finish(p if editacc>baseacc else it.base,f'Manual inner-leg readout tested after direct activation inspection. Confirmation {baseacc:.4f} -> {editacc:.4f}; save only if confirmation improves. This feature remains a coarse edge-density detector, not a verified fine seam detector.')
write('research-state.json',{'iteration':6,'incumbent':'iter-06.pt','next':'Check rescued/regressed trousers and dresses; if useful, use a spatial scrambling control and direct detector tests.'})
