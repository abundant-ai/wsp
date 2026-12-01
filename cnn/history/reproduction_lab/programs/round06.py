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
 k=s['conv2.weight'][4]; k.zero_()
 dc=s['conv1.weight'][3].sum()
 k[3]=torch.tensor([[0.5,-1.,0.5]]).repeat(3,1)/(3*dc)
 s['conv2.bias'][4]=-0.05
 w=s['head.weight'].view(10,16,5,5);w[:,4].zero_()
 w[6,4,1:4,2]=0.8
 w[4,4,1:4,2]=0.4
 w[2,4,1:4,2]=-0.4
def extra(it,b):
 r=it.probe(tag='features_before_seam',ids=range(4000),keep=True)
 print('CHANNEL4_MAX',r['b'][:,4].max(),'NONZERO',int((r['b'][:,4]>0).sum()))
run(6,'central_seam_feature','The error montage includes open-front shirts/coats confused with pullovers. Conv2 channel 4 has negligible mean activity. Repurpose this existing channel as a fixed vertical dark-seam detector built from the positive intensity channel 3, with modest center-torso readout favoring shirt/coat over pullover. This is a hand-authored feature, not learned from examples.',change,extra)
