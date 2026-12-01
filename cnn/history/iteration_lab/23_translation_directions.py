from lab import *
it=Iteration(23,__file__);base=cached('i20-incumbent');mu=base['b'].flatten(1).mean(0)
views={}
for name,fn in [('left',lambda x:F.pad(x[:,:,:,1:],(0,1))),('right',lambda x:F.pad(x[:,:,:,:-1],(1,0))),('up',lambda x:F.pad(x[:,:,1:,:],(0,0,0,1))),('down',lambda x:F.pad(x[:,:,:-1,:],(0,0,1,0)))]:
 views[name]=it.probe(tag=name,split='all',transform=fn,keep=True)['b'].flatten(1)
for name,first,second in [('horizontal','left','right'),('vertical','up','down')]:
 u=(views[first]-views[second]).mean(0);u=u/u.norm()
 for strength in [.25,.5,1.]:
  def edit(s,u=u,strength=strength):
   w=s['head.weight'];change=strength*(w@u)[:,None]*u[None,:];w-=change;s['head.bias']+=change@mu
  p=it.edit(name+str(strength).replace('.','p'),edit,reason='Suppress label-preserving displacement direction rather than smoothing entire readout')
  it.probe(p,tag=name+str(strength),split='all',cache='i01-baseline')
it.finish(it.base,'Brightness-direction removal failed confirmation; localize horizontal and vertical nuisance directions using paired shifts.')
