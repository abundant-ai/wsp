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
 w=s['head.weight'].view(10,16,5,5)
 sm=F.avg_pool2d(F.pad(w,(0,0,1,1),mode='replicate'),(3,1),stride=1)
 for c in [0,1,2,3,4,6]:w[c].lerp_(sm[c],0.2)
run(24,'vertical_head_tolerance','One-pixel vertical translations radically change pullover/coat/shirt decisions, more than horizontal translations. Test mild vertical smoothing of apparel spatial readouts (20% toward a three-row average), preserving footwear templates and every convolution. This targets excessive vertical location dependence, distinct from prior horizontal smoothing.',change)
