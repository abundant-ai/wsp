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
 ids=[k for k in range(16) if k!=4]
 old=w[:,ids].clone();common=old.mean(0,keepdim=True);v=old-common
 mean=v.mean((-2,-1),keepdim=True);r=v-mean
 strong=r*(1+0.25*((r.abs()-0.05)/0.05).clamp(0,2))
 strong-=strong.mean((-2,-1),keepdim=True)
 strong*=r.flatten(1).norm(dim=1)[:,None,None,None]/strong.flatten(1).norm(dim=1)[:,None,None,None]
 w[:,ids]=common+mean+strong
run(23,'head_salient_template_emphasis','Small residual shrinkage did not improve accuracy, but large learned spatial coefficients may be more trustworthy than near-initialization coefficients. Mildly emphasize residual magnitudes above 0.05, then restore spatial sums and each class residual norm exactly. Exclude the authored channel. This changes template shape without imposing a class score gain.',change)
