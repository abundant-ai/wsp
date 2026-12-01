from lab import *
it=Iteration(17,__file__)
for name,channels,amount in [('all-sharp',list(range(16)),.1),('all-soft',list(range(16)),-.1),('linear-sharp',[3,5,6,8,12],.2),('sparse-sharp',[0,4,9,15],.2),('linear-soft',[3,5,6,8,12],-.2)]:
 def edit(s,channels=channels,amount=amount):
  w=s['conv2.weight'];v=w[channels];w[channels]=v+amount*(v-v.mean((2,3),keepdim=True))
 p=it.edit(name,edit,reason='Vary spatial contrast while preserving each input-channel DC response and learned feature identity')
 it.probe(p,tag=name,split='all',cache='i01-baseline')
it.finish(it.base,'Foreground addition acted as brightness rather than a true conjunction; reject detector replacement and isolate existing second-layer spatial contrast.')
