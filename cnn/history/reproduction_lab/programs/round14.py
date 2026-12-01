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
 s['conv2.weight'][4].zero_()
 s['conv2.weight'][4,1].fill_(1/9)
 s['conv2.weight'][4,6].fill_(1/9)
 s['conv2.bias'][4]=-float(s['conv1.bias'][1]+s['conv1.bias'][6])
 w=s['head.weight'].view(10,16,5,5);w[:,4].zero_()
 w[6,4,1:4,1:4]=0.35
 w[0,4,1:4,1:4]=-0.15
 w[2,4,1:4,1:4]=-0.15
run(14,'interior_texture_feature','The seam detector fires rarely on apparel, and error images show patterned shirts mistaken for plain tops/pullovers. Replace the authored channel with a fixed interior-texture detector: average opposing first-layer edge channels, subtract their black-background level, and read central torso responses as modest shirt evidence. No original active channel is removed.',change)
