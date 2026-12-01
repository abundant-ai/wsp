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
 for c in [0,1,2,3,4,6]:
  for k in [3,14]:
   old=w[c,k].clone();flip=old.flip(-1)
   shifted=F.pad(flip,(1,0))[:,:5]
   reflected=(flip+shifted)*0.5
   reflected+=(old.sum()-reflected.sum())/25
   w[c,k].lerp_(reflected,0.3)
run(18,'aligned_intensity_symmetry','The failed blanket head reflection ignored oriented channels and pooling phase. Restrict reflection averaging to the two near-isotropic intensity channels (3,14), use the half-cell horizontal offset implied by final receptive-field centers 4.5..20.5 versus image center 13.5, and preserve each spatial coefficient sum. Apply only to apparel.',change)
