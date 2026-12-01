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
 shape=torch.zeros(5,5)
 shape[3:5,0]=0.5;shape[3:5,4]=0.5
 shape[0:2,0]=-0.5;shape[0:2,4]=-0.5
 w[0,4]+=shape
 w[2,4]-=shape*0.5
 w[4,4]-=shape*0.5
run(28,'short_sleeve_side_profile','The valley-channel maps place top side boundaries lower than the broad upper sides of coats and pullovers. Add a zero-sum upper-versus-lower outer-column shape contrast favoring short-sleeve tops over long-sleeve garments. Its zero sum avoids a global feature-level bias.',change)
