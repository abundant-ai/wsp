import json, torch
from pathlib import Path
import torch.nn.functional as F
from lab import Iteration, state, metrics, paired
from model import load
torch.set_printoptions(precision=4,linewidth=180,sci_mode=False)
def run(n,name,reason,change,extra=None):
 it=Iteration(n,__file__)
 b=it.probe(tag='base_practice',ids=range(4000))
 if extra: extra(it,b)
 p=it.edit(name,change,reason=reason)
 r=it.probe(p=p,tag='candidate_practice',ids=range(4000))
 print('PAIRED_PRACTICE',paired(b,r),flush=True)
 it.use_data('development.pt')
 bd=it.probe(tag='base_development',ids=range(50000))
 d=it.probe(p=p,tag='candidate_development',ids=range(50000))
 delta=paired(bd,d);print('PAIRED_DEVELOPMENT',delta,flush=True)
 accept=delta['gain']>0
 evidence=reason+' Development paired result '+json.dumps(delta)+'. Practice paired result '+json.dumps(paired(b,r))+'. '+('Accepted.' if accept else 'Rejected.')
 it.finish(p if accept else it.base,evidence)
 with Path('RESEARCH.txt').open('a') as f:f.write('\nRound '+str(n)+': '+evidence+'\n')
def change(s):
 s['head.bias'][6]+=0.4
 s['head.bias'][0]+=0.15
def extra(it,b):
 m=load(it.base).cuda()
 print('BLANK_LOGITS',m(torch.zeros(1,1,28,28,device='cuda')).cpu())
 print('MEAN_LOGITS',b['z'].mean(0))
 print('PREDICTION_COUNTS',torch.bincount(b['z'].argmax(1),minlength=10))
 print('CONFUSION',metrics(b['z'],b['y'])['confusion'])
run(2,'shirt_top_threshold','Shirts remain under-recognized (47% recall) after the pullover correction. Add a modest fixed +0.4 shirt and +0.15 top bias to protect these competing lightweight-garment classes; test whether residual errors are primarily thresholds.',change,extra)
