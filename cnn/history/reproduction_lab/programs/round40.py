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
 yy,xx=torch.meshgrid(torch.arange(-1,2,dtype=torch.float32),torch.arange(-1,2,dtype=torch.float32),indexing='ij')
 ids=[k for k in range(16) if k!=4]
 w=s['conv2.weight'][ids].clone()
 plane=w.mean((-2,-1),keepdim=True)+(w*xx).sum((-2,-1),keepdim=True)*xx/6+(w*yy).sum((-2,-1),keepdim=True)*yy/6
 s['conv2.weight'][ids]=w.lerp(plane,0.2)
run(40,'conv2_spatial_moment_denoising','Conv2 effective kernels show clear low-order intensity and edge structure. Remove 20% of each original conv2 kernel component orthogonal to its DC and first spatial moments, excluding the authored channel. Unlike spectral tail shrinkage, this specifically suppresses higher-order spatial irregularity while preserving channel mixing and principal edge locations.',change)
