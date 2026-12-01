from lab import *
it=Iteration(39,__file__);mu=cached('i30-selected')['b'].mean(0)
for name,a,b,ch,rows,cols,sign in [('sleeve',4,2,5,[1,2,3,4],[0],1),('shirt-outline',6,0,12,[1,2,3,4],[3,4],-1),('shoe-body',7,9,3,[2,3],[1,2],1)]:
 for amount in [.1,.25]:
  def edit(s,a=a,b=b,ch=ch,rows=rows,cols=cols,sign=sign,amount=amount):
   delta=torch.zeros(16,5,5)
   for row in rows:
    for col in cols:delta[ch,row,col]=sign*amount
   h=s['head.weight'].view(10,16,5,5);h[a]+=delta;h[b]-=delta;offset=(delta*mu).sum();s['head.bias'][a]-=offset;s['head.bias'][b]+=offset
  p=it.edit(name+str(amount).replace('.','p'),edit,reason='Test localized residual evidence found among near-boundary examples, with constant-logit control removed')
  it.probe(p,tag=name+str(amount),split='all')
it.finish(it.base,'Component doses do not improve selection; test specific spatial evidence previously observed within ambiguous class pairs.')
