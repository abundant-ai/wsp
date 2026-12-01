from lab import *
it=Iteration(27,__file__);it.base='i26-2-into-1.pt'
for kind in ['dark-vertical','bright-vertical','dark-horizontal']:
 def edit(s,kind=kind):
  kernel=torch.tensor([[.5,-1,.5],[.5,-1,.5],[.5,-1,.5]])/3
  if kind=='bright-vertical':kernel=-kernel
  if kind=='dark-horizontal':kernel=kernel.T
  s['conv1.weight'][2,0]=kernel;s['conv1.bias'][2]=-.05
  s['conv2.weight'][14]=0;s['conv2.weight'][14,2,:,1]=1/3;s['conv2.bias'][14]=-.02;s['head.weight'][:,350:375]=0
 p=it.edit(kind,edit,reason='Install fine feature in algebraically freed channel two; keep original edge channels intact')
 d=it.probe(p,tag=kind,split='all',keep=True)
 for c in [0,1,2,4,6,7,9]:print(kind,c,round(float(d['b'][d['y']==c,14,1:4,2].mean()),4))
it.finish(it.base,'Consolidating channel two into one preserves and slightly improves practice accuracy; use freed capacity for disconnected feature tests.')
