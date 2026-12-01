from lab import *
it=Iteration(21,__file__)
# Receptive-field centers are 4.5+4*j; the image midpoint 13.5 maps to j=2.25, not 2.
for geometry in ['naive','offset']:
 for amount in [.1,.25,.5]:
  def edit(s,geometry=geometry,amount=amount):
   w=s['head.weight'].view(10,16,5,5)
   for c in [0,1,2,3,4,6,8]:
    for ch in [3,5,6,8,12]:
     h=w[c,ch].clone();target=h.flip(-1)
     if geometry=='offset':target=.5*(target+F.pad(target,(1,0),mode='replicate')[:,:5])
     w[c,ch]=(1-amount)*h+amount*target
  p=it.edit(geometry+str(amount).replace('.','p'),edit,reason='Test reflection around the true image center for low-frequency feature channels')
  it.probe(p,tag=geometry+str(amount),split='all',cache='i01-baseline')
it.finish(it.base,'Near-boundary analysis shows many new detectors are redundant; test the pooling geometry behind failed naive symmetry edits.')
