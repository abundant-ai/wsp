from lab import *
it=Iteration(14,__file__)
def remove(s):s['conv2.weight'][:,0]=0
p=it.edit('disconnect-zero',remove,reason='Measure cost of repurposing the least-disruptive early feature')
it.probe(p,tag='disconnect',split='all')
for kind in ['vertical','horizontal']:
 def edit(s,kind=kind):
  s['conv2.weight'][:,0]=0;s['conv1.weight'][0]=0;s['conv1.bias'][0]=-.05
  kernel=torch.tensor([[.5,-1,.5],[.5,-1,.5],[.5,-1,.5]])/3
  if kind=='horizontal':kernel=kernel.T
  s['conv1.weight'][0,0]=kernel
  s['conv2.weight'][14]=0;s['conv2.weight'][14,0,:,1]=1/3;s['conv2.bias'][14]=-.02;s['head.weight'][:,350:375]=0
 p=it.edit(kind,edit,reason='Detect sub-pooling dark detail directly from pixels, then require vertical persistence')
 d=it.probe(p,tag=kind,split='all',keep=True)
 for c in [0,2,4,5,6,7,8,9]:
  a=d['b'][d['y']==c,14];print(kind,c,'center',a.mean(0)[:,2].tolist(),'lower',float(a[:,2:].mean()))
it.finish(it.base,'All early channels contribute; measure the explicit cost of replacing channel zero and whether pixel-scale seam signals survive pooling.')
