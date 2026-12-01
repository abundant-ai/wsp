from lab import *
it=Iteration(36,__file__)
for cap in [.03,.08,.2]:
 def edit(s,cap=cap):
  s['conv2.weight'][6]=s['conv2.weight'][14].clone();s['conv2.bias'][6]=s['conv2.bias'][14]-cap
  h=s['head.weight'].view(10,16,5,5);h[:,6]=-h[:,14]
 p=it.edit('cap-'+str(cap).replace('.','p'),edit,base='i35-6-into-8.pt',reason='Compile min(seam activation, cap) exactly using a second ReLU channel to limit false-positive influence')
 it.probe(p,tag=str(cap),split='all')
it.finish(it.base,'Consolidation alone loses accuracy; test whether the freed channel can pay for itself by limiting excessive seam responses.')
