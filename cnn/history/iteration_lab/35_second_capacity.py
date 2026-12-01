from lab import *
it=Iteration(35,__file__)
w=state(it.base);dc1=w['conv1.weight'].flatten(1).sum(1);dc2=w['conv2.weight'].sum((2,3))@dc1;offset=w['conv2.bias']+w['conv2.weight'].sum((2,3))@w['conv1.bias']
print('DC',dc2.tolist())
for old,new in [(3,12),(12,3),(8,6),(6,8),(5,12)]:
 def edit(s,old=old,new=new):
  ratio=dc2[old]/dc2[new];shift=offset[old]-ratio*offset[new];h=s['head.weight'].view(10,16,5,5);gone=h[:,old].clone();h[:,new]+=ratio*gone;s['head.bias']+=shift*gone.sum((1,2));h[:,old]=0
 p=it.edit(f'{old}-into-{new}',edit,reason='Check algebraic consolidation of high-activity second-layer channels to free capacity without replacing useful structure')
 it.probe(p,tag=f'{old}-{new}',split='all')
it.finish(it.base,'Shape/mass rescaling failed; inspect redundant second-layer channels as a route to multi-feature circuits.')
