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
 s['conv1.weight']*=1.2
 s['head.weight']/=1.2
def extra(it,b):
 for key in ['conv2.weight','head.weight']:
  w=state(it.base)[key];u,sv,v=torch.linalg.svd(w.flatten(1),full_matrices=False)
  print('SINGULAR_VALUES',key,sv)
run(9,'contrast_threshold_rebalance','Several apparel classes have darker errors than correct examples, while positive early-layer biases generate substantial background responses. Increase first-layer input gain by 20%, with reciprocal head gain to preserve the homogeneous signal scale. This directly tests reduced relative influence of fixed convolution biases, without changing architecture or normalizing inputs.',change,extra)
