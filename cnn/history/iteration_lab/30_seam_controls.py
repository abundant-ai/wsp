from lab import *
it=Iteration(30,__file__);it.base='i29-strong-threshold.pt';d=it.probe(tag='selected',split='all',keep=True)
h=state(it.base)['head.weight'].view(10,16,5,5)[6,14];offset=float((d['b'][:,14]*h).sum((1,2)).mean())
def offset_edit(s):s['head.weight'].view(10,16,5,5)[6,14]=0;s['head.bias'][6]+=offset
p=it.edit('constant-control',offset_edit,reason='Replace seam-dependent correction with its mean score shift')
it.probe(p,tag='constant',split='all')
def reverse(s):s['head.weight'].view(10,16,5,5)[6,14]*=-1
p=it.edit('reverse-control',reverse,reason='Reverse the sign while retaining identical feature and weight magnitude')
it.probe(p,tag='reverse',split='all')
for name,fn in [('dim',lambda x:x*.7),('right',lambda x:F.pad(x[:,:,:,:-1],(1,0)))]:
 a=it.probe('i26-2-into-1.pt',tag=name+'-before',split='all',transform=fn)
 b=it.probe(tag=name+'-after',split='all',transform=fn);print('TRANSFER',name,paired(a,b))
it.finish(it.base,'Higher threshold improves seam confirmation to 83.33%; test constant-offset, sign reversal, and transformed-input controls.')
