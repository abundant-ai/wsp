from lab import *
it=Iteration(11,__file__)
for name,channels,amount in [('luminance-sharp',[1,2,5,6],.25),('luminance-strong',[1,2,5,6],.5),('luminance-smooth',[1,2,5,6],-.25),('edge-strong',[0,3,4,7],.25),('edge-soft',[0,3,4,7],-.25)]:
 def edit(s,channels=channels,amount=amount):
  w=s['conv1.weight'];v=w[channels];w[channels]=v+amount*(v-v.mean((2,3),keepdim=True))
 p=it.edit(name,edit,reason='Separate spatial contrast from brightness response while keeping each filter DC gain fixed')
 it.probe(p,tag=name,split='all')
it.finish(it.base,'Channel-six dose response peaks at retained half-strength; next test feature contrast without changing brightness gain.')
