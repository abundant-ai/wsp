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
 w=s['head.weight'];b=s['head.bias'];common=w.mean(0,keepdim=True);bc=b.mean()
 v=w-common;mask=torch.ones_like(v);mask[:,100:125]=0
 norms=(v*mask).norm(dim=1);target=norms.log().mean().exp()
 scale=(target/norms).sqrt()
 print('READOUT_NORMS',norms,'SCALE',scale)
 s['head.weight']=common+v*scale[:,None]
 s['head.bias']=bc+(b-bc)*scale
run(16,'partial_readout_norm_equalization','Different classifier row lengths can create unequal effective margins. Partially equalize class-centered readout norms using the square root of the weight-only norm ratio; exclude the hand-authored seam from norm estimation and transform biases consistently. This tests angular evidence versus norm-driven class preference without fitting any data.',change)
