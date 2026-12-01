from lab import *
it=Iteration(46,__file__)
for name,fn in [('dim',lambda x:x*.7),('bright',lambda x:(x*1.3).clamp(0,1)),('background',lambda x:x*.95+.05)]:
 a=it.probe('initial.pt',tag=name+'-initial',split='all',transform=fn)
 b=it.probe(tag=name+'-edited',split='all',transform=fn);print('PAIRED',name,paired(a,b))
it.finish(it.base,'Evaluate full accumulated edit under brightness changes; these are practice diagnostics, not held-out results.')
