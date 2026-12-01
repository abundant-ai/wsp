from lab import *
it=Iteration(34,__file__);mu=cached('i30-selected')['b'].mean(0)
for group,classes in [('apparel',[0,1,2,3,4,6,8]),('all',list(range(10)))]:
 for gain in [-.1,.1,.25]:
  def edit(s,classes=classes,gain=gain):
   h=s['head.weight'].view(10,16,5,5);change=gain*(h[classes]-h[classes].mean((2,3),keepdim=True));h[classes]+=change;s['head.bias'][classes]-=(change*mu).sum((1,2,3))
  p=it.edit(group+str(gain).replace('.','p'),edit,reason='Change spatial-shape evidence relative to channel mass while preserving mean class logits')
  it.probe(p,tag=group+str(gain),split='all')
it.finish(it.base,'Simple class gain worsens confusions; isolate spatial shape evidence from global activation mass.')
