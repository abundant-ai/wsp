"""Summarize only observed predictions; never evaluate a new candidate from cached features."""
import torch
from pathlib import Path

def summary(name):
    a=torch.load('diagnostics/baseline.pt',weights_only=True)
    b=torch.load('diagnostics/'+name+'.pt',weights_only=True)
    ix=b['indices'];y=b['y'];old=a['pred'][ix];new=b['pred']
    print(name,'fixed',int(((old!=y)&(new==y)).sum()),'regressed',int(((old==y)&(new!=y)).sum()),
          'confusion',torch.bincount(y*10+new,minlength=100).view(10,10).tolist())

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:summary(name)
