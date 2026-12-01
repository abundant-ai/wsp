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
 kernel=(s['conv2.weight'][3]+s['conv2.weight'][14])*0.5
 bias=(s['conv2.bias'][3]+s['conv2.bias'][14])*0.5
 w=s['head.weight'].view(10,16,5,5)
 merged=w[:,3]+w[:,14]
 s['conv2.weight'][3]=kernel;s['conv2.bias'][3]=bias
 s['conv2.weight'][14]=kernel;s['conv2.bias'][14]=bias-3.0
 w[:,3]=merged;w[:,14]=-0.2*merged
run(38,'intensity_soft_saturation','Channels 3 and 14 are nearly redundant, and pooling their readouts had little effect. Merge their filters/readouts and repurpose channel 14 as a thresholded copy at activation 3.0 with negative 20% feedback. This implements a piecewise-linear soft saturation of strong intensity evidence inside the unchanged architecture, targeting brightness-driven garment confusion.',change)
