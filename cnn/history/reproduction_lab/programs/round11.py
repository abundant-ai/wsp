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
 m=load('iter-10.pt').cuda()
 bg=m.activations(torch.zeros(1,1,28,28,device='cuda'))[1][0,:,0,0].cpu()*0.5
 bg[4]=0
 s['conv2.bias']-=bg
 s['head.bias']+=(s['head.weight'].view(10,16,5,5)*bg[None,:,None,None]).sum((1,2,3))
run(11,'compensated_background_suppression','Blank-image diagnostics reveal substantial conv2 background levels (up to 1.09). Subtract half the blank response from each conv2 bias and add its exact linear contribution to head.bias. Outputs stay identical where activations remain above threshold; only weak/suppressed responses are clipped. Test whether this removes unstable background evidence.',change)
