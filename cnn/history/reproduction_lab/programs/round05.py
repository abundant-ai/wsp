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
 for c in [0,1,2,3,4,6]: w[c].lerp_(w[c].flip(-1),0.2)
def extra(it,b):
 it.probe(tag='flipped_diagnostic',ids=range(4000),transform=lambda x:x.flip(-1))
 x=it.data['x']; y=it.data['y'];pred=b['z'].argmax(1)
 strength=x.mean((1,2,3))
 for c in range(10):
  mask=y==c
  print('INTENSITY',c,'correct',strength[mask&(pred==y)].mean().item(),'wrong',strength[mask&(pred!=y)].mean().item())
 from PIL import Image,ImageDraw
 pairs=[(2,4),(4,2),(6,2),(6,0),(0,6),(6,4)]
 im=Image.new('RGB',(12*84,len(pairs)*108),'white');draw=ImageDraw.Draw(im)
 for row,(true,pr) in enumerate(pairs):
  ids=torch.where((y==true)&(pred==pr))[0][:12]
  for col,idx in enumerate(ids):
   a=Image.fromarray((255*x[idx,0]).numpy().astype('uint8')).resize((84,84))
   im.paste(a,(col*84,row*108));draw.text((col*84,row*108+85),f'{int(idx)} {true}>{pr}',fill='black')
 im.save('diagnostics/errors.png')
run(5,'partial_apparel_reflection','Clothing labels are reflection-invariant. Test a modest head-only horizontal reflection average for apparel, leaving directional footwear and bags intact. Convolutional channel orientation and pooling offsets may limit this approximation; a flipped-input diagnostic measures the underlying asymmetry.',change,extra)
