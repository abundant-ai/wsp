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
 xx=torch.arange(-1,2,dtype=torch.float32).repeat(3,1)
 for k in [0,3]:
  w=s['conv1.weight'][k]
  odd=(w-w.flip(-1))*0.5
  linear=(odd*xx).sum()*xx/6
  w-=0.5*(odd-linear)
run(36,'intensity_filter_mirror_residual_cleanup','The dominant positive-DC filters should primarily encode brightness and low-order shape, while edge channels carry direction. Remove half of only their higher-order horizontal-odd residual, preserving DC and horizontal first moment exactly. This is narrower than the unsuccessful all-filter plane projection and leaves the learned principal orientation intact.',change)
