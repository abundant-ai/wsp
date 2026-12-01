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
 anchor=3
 for k in [1,6]:
  ratio=s['conv1.weight'][k].sum()/s['conv1.weight'][anchor].sum()
  s['conv1.weight'][k]-=ratio*s['conv1.weight'][anchor]
  s['conv1.bias'][k]-=ratio*s['conv1.bias'][anchor]
  s['conv2.weight'][:,anchor]+=ratio*s['conv2.weight'][:,k]
def extra(it,b):
 r=it.probe(tag='seam_maps',ids=range(4000),keep=True)
 for c in [0,2,4,6]:print('SEAM_MAP',c,r['b'][r['y']==c,4].mean(0))
run(19,'dc_neutral_edge_basis','Opposing edge channels 1 and 6 have nonzero negative DC responses, which make edges depend on garment brightness. Subtract their DC component using intensity channel 3 as an existing basis and analytically absorb that basis change into conv2. The linear network would be unchanged; this tests a more brightness-neutral nonlinear edge code.',change,extra)
