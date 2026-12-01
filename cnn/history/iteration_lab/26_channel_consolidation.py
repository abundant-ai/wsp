from lab import *
it=Iteration(26,__file__);it.base='i25-shoe-reverse.pt'
a=cached('i01-baseline')['a'];print('correlations',torch.corrcoef(a.permute(1,0,2,3).flatten(1))[[1,2,5,6]][:,[1,2,5,6]].tolist())
for old,new in [(5,1),(2,1),(1,5),(2,5)]:
 def edit(s,old=old,new=new):
  ratio=s['conv1.weight'][old].sum()/s['conv1.weight'][new].sum();offset=s['conv1.bias'][old]-ratio*s['conv1.bias'][new]
  removed=s['conv2.weight'][:,old].clone();s['conv2.weight'][:,new]+=ratio*removed;s['conv2.bias']+=offset*removed.sum((1,2));s['conv2.weight'][:,old]=0
 p=it.edit(f'{old}-into-{new}',edit,reason='Algebraic DC-response matching to consolidate similar luminance channels without numerical fitting')
 it.probe(p,tag=f'{old}-{new}',split='all',cache='i01-baseline')
it.finish(it.base,'Retain weaker shoe direction correction after dose test; investigate analytically freeing an early feature slot.')
