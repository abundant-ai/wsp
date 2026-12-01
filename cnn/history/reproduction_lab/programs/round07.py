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
 common=w.mean(0,keepdim=True); v=w-common
 mean=v.mean((-2,-1),keepdim=True);res=v-mean
 shrunk=res.sign()*(res.abs()-0.0125).clamp_min(0)
 shrunk-=shrunk.mean((-2,-1),keepdim=True)
 w.copy_(common+mean+shrunk)
def extra(it,b):
 r=it.probe(tag='seam_activations',ids=range(4000),keep=True)
 seam=r['b'][:,4,1:4,2].sum(1)
 print('SEAM_QUANTILES',torch.quantile(seam,torch.tensor([0.,0.5,0.9,0.99,1.])))
 for c in [0,2,4,6]:print('SEAM_CLASS',c,seam[r['y']==c].mean().item())
run(7,'spatial_residual_shrinkage','The epoch-3 head may retain small random spatial coefficients. Apply fixed soft threshold 0.0125 to class-centered within-channel spatial residuals, restoring each spatial sum exactly. This tests denoising while preserving channel-level brightness evidence and softmax-common components.',change,extra)
