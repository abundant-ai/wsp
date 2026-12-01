from lab import *
it=Iteration(7,__file__)
def detector(s):
 s['conv2.weight'][14].zero_();s['conv2.bias'][14]=-.1
 # First-layer channel 5 is a bright-patch detector. Detect a dark center between bright sides.
 s['conv2.weight'][14,5,:,0]=1/6;s['conv2.weight'][14,5,:,2]=1/6;s['conv2.weight'][14,5,:,1]=-1/3
 s['head.weight'][:,14*25:15*25]=0
p=it.edit('seam-disconnected',detector,reason='Encode local dark vertical seam, with outgoing weights zero for diagnostic isolation')
d=it.probe(p,tag='seam',split='all',keep=True)
for c in range(10):
 a=d['b'][d['y']==c,14];print('class',c,'mean map',a.mean(0).tolist())
for c,other in [(4,2),(6,2),(6,0)]:
 for name,m in [('correct',(d['y']==c)&(d['z'].argmax(1)==c)),('error',(d['y']==c)&(d['z'].argmax(1)==other))]:
  a=d['b'][m,14];print(c,other,name,'center',float(a[:,:,2].mean()),'flanks',float(a[:,:,[0,4]].mean()))
it.finish(it.base,'Spatial smoothing damaged learned distinctions; inspect an explicit seam circuit before connecting it.')
