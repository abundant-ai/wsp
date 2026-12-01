from lab import *
it=Iteration(6,__file__);it.base='i04-6-whole.pt'
for kind in ['vertical','horizontal','mirror']:
 for amount in [.25,.5]:
  def edit(s,kind=kind,amount=amount):
   w=s['head.weight'].view(10,16,5,5);ix=[0,1,2,3,4,6,8];h=w[ix].clone()
   if kind=='mirror':target=h.flip(-1)
   else:
    dim=-2 if kind=='vertical' else -1
    pad=(0,0,1,1) if dim==-2 else (1,1,0,0)
    q=F.pad(h,pad,mode='replicate');target=(q[:,:,0:5,:]+q[:,:,2:7,:])*.5 if dim==-2 else (q[:,:,:,0:5]+q[:,:,:,2:7])*.5
   w[ix]=(1-amount)*h+amount*target
  p=it.edit(kind+str(amount).replace('.','p'),edit,reason='Reduce position sensitivity in apparel while preserving footwear orientation')
  it.probe(p,tag=kind+str(amount),split='all',cache='i01-baseline')
it.finish(it.base,'Adopt channel-six attenuation after 82.90% practice confirmation versus 82.47% baseline; investigate spatial sensitivity separately.')
