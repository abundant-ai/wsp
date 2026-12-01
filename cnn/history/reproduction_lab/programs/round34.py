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
 ratio=s['conv1.weight'][5].sum()/s['conv1.weight'][3].sum()
 s['conv2.weight'][4].zero_();s['conv2.weight'][4,5,1,1]=1;s['conv2.weight'][4,3,1,1]=-ratio
 s['conv2.bias'][4]=-0.04
 w=s['head.weight'].view(10,16,5,5);w[:,4].zero_()
 w[6,4,1:4,1:4]=0.4
 w[2,4,1:4,1:4]=-0.1
run(34,'brightness_neutral_native_texture','The native texture shortcut generated too many garment false positives. Remove its uniform-intensity component analytically using the ratio of source filter DC sums and the existing intensity channel, before the authored conv2 ReLU. Keep a small positive-texture threshold and the same modest torso readout. This distinguishes contrast from raw feature brightness.',change)
