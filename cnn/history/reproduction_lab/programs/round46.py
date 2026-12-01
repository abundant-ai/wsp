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
 ids=[0,2,3,4,6]
 source=state('iter-32.pt')['head.weight'][ids].clone();source-=source.mean(0,keepdim=True);source[:,100:125]=0
 u,d,vh=torch.linalg.svd(source,full_matrices=False)
 factors=torch.ones_like(d);good=d>1e-5;target=d[good].log().mean().exp();factors[good]=(target/d[good]).pow(0.25)
 transform=(u*factors)@u.T
 delta=torch.tensor([0.2,0.,-0.2,0.,0.])
 s['head.bias'][ids]-=transform@delta
run(46,'interaction_audit_top_dress_bias','The top/dress correction was a small gain and interacted with shirt recall. Remove precisely its contribution in the current head coordinates, propagating the original bias delta through the already accepted apparel spectral transform. This audits the correction after the later readout changes rather than simply subtracting an incorrect raw bias.',change)
