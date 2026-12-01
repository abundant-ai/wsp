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
 ids=[i for i in range(16) if i!=4]
 w=s['conv2.weight'][ids].clone();mean=w.mean((-2,-1),keepdim=True)
 residual=(w-mean).flatten(1)
 u,d,v=torch.linalg.svd(residual,full_matrices=False)
 tail=(u[:,6:]*d[6:])@v[6:]
 s['conv2.weight'][ids]=w-0.2*tail.reshape_as(w)
run(10,'conv2_spectral_denoising','Conv2 has a few strong singular directions and a long lower-energy tail. Test mild removal (20%) of residual components beyond rank six, after excluding the authored seam and preserving each input-channel kernel DC sum. This is weight-only spectral algebra, with no fit to labels or outputs.',change)
