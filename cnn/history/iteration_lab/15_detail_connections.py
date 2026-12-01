from lab import *
it=Iteration(15,__file__)
for kind in ['vertical','horizontal']:
 for strength in [2.,4.,8.]:
  def edit(s,kind=kind,strength=strength):
   h=s['head.weight'].view(10,16,5,5)
   if kind=='vertical':
    h[4,14,1:4,2]=strength;h[6,14,1:4,2]=strength
   else:h[7,14,2:4,1:4]=strength/3
  p=it.edit(kind+'-'+str(int(strength)),edit,base='i14-'+kind+'.pt',reason='Wire observed pixel-scale seam or sole-texture signals into specified class margins')
  it.probe(p,tag=kind+str(strength),split='all')
it.finish(it.base,'Fine detector now distinguishes coat/shirt center detail; test whether its gain exceeds the lost original feature.')
