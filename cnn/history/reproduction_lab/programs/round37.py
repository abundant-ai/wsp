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
 ids=[5,7,9];w=s['head.weight'][ids].clone();b=s['head.bias'][ids].clone()
 mean=w.mean(0,keepdim=True);v=w-mean
 u,d,vh=torch.linalg.svd(v,full_matrices=False)
 factors=torch.ones_like(d);good=d>1e-5;target=d[good].log().mean().exp();factors[good]=(target/d[good]).pow(0.25)
 transform=(u*factors)@u.T
 s['head.weight'][ids]=mean+transform@(w-mean)
 s['head.bias'][ids]=b.mean()+transform@(b-b.mean())
run(37,'footwear_readout_spectral_balance','The mild spectral balancing helped within apparel. Apply the same fixed algebra to the separate sandal/sneaker/boot readout family, preserving its mean score and only rebalancing its two discriminative directions. This tests whether sneaker/boot confusion partly reflects unequal readout direction scales.',change)
