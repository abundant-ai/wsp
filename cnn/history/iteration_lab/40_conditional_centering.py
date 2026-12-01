from lab import *
it=Iteration(40,__file__);d=cached('i30-selected')
for name,a,b,ch,rows,cols,sign in [('sleeve',4,2,5,[1,2,3,4],[0],1),('shirt-outline',6,0,12,[1,2,3,4],[3,4],-1),('shoe-body',7,9,3,[2,3],[1,2],1)]:
 pred=d['z'].argmax(1);mask=((pred==a)|(pred==b))&((d['z'][:,a]-d['z'][:,b]).abs()<1);mu=d['b'][mask].mean(0)
 for amount in [.1,.25]:
  def edit(s,a=a,b=b,ch=ch,rows=rows,cols=cols,sign=sign,amount=amount,mu=mu):
   delta=torch.zeros(16,5,5)
   for row in rows:
    for col in cols:delta[ch,row,col]=sign*amount
   h=s['head.weight'].view(10,16,5,5);h[a]+=delta;h[b]-=delta;offset=(delta*mu).sum();s['head.bias'][a]-=offset;s['head.bias'][b]+=offset
  p=it.edit(name+str(amount).replace('.','p'),edit,reason='Center residual feature on unlabeled ambiguous predictions for this pair, rather than the global image population')
  it.probe(p,tag=name+str(amount),split='all')
it.finish(it.base,'Global centering confused class presence with pairwise evidence; test centering at the actual decision boundary.')
