from lab import *

it=Iteration(10,__file__)
def readout(s):
    s['head.weight'].view(10,16,5,5)[1,4,2:5,2]=1.
    s['head.bias'][1]-=.15
p=it.edit('fine-trouser-gap',readout,base='i09-disconnected-fine-valley.pt',reason='The pre-pooling valley detector responds to difficult trouser examples that the coarse valley detector misses. Sum its lower three central positions as trouser evidence, with a small 0.15 offset to keep weak dress texture approximately neutral. Coefficients are manually authored, without fitting or a candidate sweep.')
out=it.probe(p,tag='fine-gap-practice',split='all',keep=True)
ref=cached('i03-coat-offset-practice');consolidated=cached('i08-consolidated-practice');ix=split_ids('confirm')
print('PRACTICE_PAIRED',paired(ref,out));print('FEATURE_ONLY_PAIRED',paired(consolidated,out))
it.use_data('development.pt');dev=it.probe(p,tag='fine-gap-development',ids=torch.arange(50000),keep=True)
base=diag('i03-coat-offset-development');cons=diag('i08-consolidated-development')
print('DEVELOPMENT_PAIRED',paired(base,dev));print('DEVELOPMENT_FEATURE_ONLY_PAIRED',paired(cons,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy']
it.finish(p if editacc>baseacc else it.base,f'First fine-detail behavioral candidate: early-channel consolidation plus hand-coded valley detector and trouser readout. Confirmation {baseacc:.4f} -> {editacc:.4f}; compare separately against consolidation-only to identify feature effect. Select only on improved confirmation.')
write('research-state.json',{'iteration':10,'incumbent':'iter-10.pt','next':'Audit first ten iterations and investigate whether fine detector gains survive causal controls; then return to dominant clothing errors. No automatic fitting or hidden/later-weight access.'})
