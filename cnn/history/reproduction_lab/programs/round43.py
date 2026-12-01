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
 ratio=s['conv1.weight'][2].sum()/s['conv1.weight'][3].sum()
 s['conv1.weight'][2]-=ratio*s['conv1.weight'][3]
 s['conv1.bias'][2]-=ratio*s['conv1.bias'][3]
 s['conv2.weight'][:,3]+=ratio*s['conv2.weight'][:,2]
run(43,'first_layer_intensity_residual_basis','Channel 2 is a weak redundant positive-intensity feature. Recode it as a DC-free residual relative to the principal intensity channel 3, with exact downstream linear basis compensation. This tests whether nonlinear residual detail is more useful than another brightness path at the first layer, where the second-layer residual experiment had only a small effect.',change)
