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
 w=s['conv1.weight']
 yy,xx=torch.meshgrid(torch.arange(-1,2,dtype=w.dtype),torch.arange(-1,2,dtype=w.dtype),indexing='ij')
 plane=w.mean((-2,-1),keepdim=True)+(w*xx).sum((-2,-1),keepdim=True)*xx/6+(w*yy).sum((-2,-1),keepdim=True)*yy/6
 w.lerp_(plane,0.25)
run(4,'conv1_remove_irregular_residual','The eight 3x3 first-layer filters mix clear DC/edge structure with irregular high-order components. Remove one quarter of the residual orthogonal to constant, horizontal-ramp and vertical-ramp bases, preserving DC and first spatial moments exactly. Test whether initialization noise remains in local filters.',change)
