from lab import *
it=Iteration(16,__file__)
# Trouser regressions show that a center seam is not enough: require sustained foreground on both sides.
for threshold in [.05,.12,.2]:
 def edit(s,threshold=threshold):
  s['conv2.weight'][14,5,:,0]=.05;s['conv2.weight'][14,5,:,2]=.05
  s['conv2.bias'][14]=-threshold
  h=s['head.weight'].view(10,16,5,5);h[:,14]=0;h[4,14,1:4,2]=3;h[6,14,1:4,2]=3
 p=it.edit('gated-'+str(threshold).replace('.','p'),edit,base='i14-vertical.pt',reason='Require local foreground support to avoid promoting dark trouser gaps')
 it.probe(p,tag=str(threshold),split='all')
it.finish(it.base,'Ungated fine detail lost more existing information than it added; test foreground gating before abandoning replacement.')
