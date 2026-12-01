from lab import *
it=Iteration(18,__file__)
for kind in ['texture','seam','horizontal']:
 def edit(s,kind=kind):
  s['conv2.weight'][14]=0;s['conv2.bias'][14]=-.12;s['head.weight'][:,350:375]=0
  if kind=='texture':s['conv2.weight'][14,[0,3,4,7]]=1/36
  elif kind=='seam':
   s['conv2.weight'][14,3,:,0]=1/3;s['conv2.weight'][14,0,:,2]=1/3
  else:
   s['conv2.weight'][14,4,0,:]=1/3;s['conv2.weight'][14,7,2,:]=1/3
 p=it.edit(kind,edit,reason='Compose existing edge features in unused channel fourteen without replacing any original feature')
 d=it.probe(p,tag=kind,split='all',keep=True)
 for c in [0,2,4,5,6,7,8,9]:
  a=d['b'][d['y']==c,14];print(kind,c,'center',round(float(a[:,1:4,1:4].mean()),4),'top',round(float(a[:,:2,1:4].mean()),4),'bottom',round(float(a[:,3:,1:4].mean()),4))
it.finish(it.base,'Contrast changes give no clear gain; inspect nonlinear combinations of existing edges using only unused capacity.')
