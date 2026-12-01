import hashlib,json,time
from pathlib import Path
import torch
from model import load
from lab import metrics
assert torch.cuda.is_available()
torch.set_num_threads(4); torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
m=load('initial.pt').cuda()
r={'gpu':torch.cuda.get_device_name(),'initial_sha256':hashlib.sha256(Path('initial.pt').read_bytes()).hexdigest(),'splits':{}}
for name in ['development','practice']:
 d=torch.load(name+'.pt',weights_only=True)
 z=torch.cat([m(x.cuda()).cpu() for x in d['x'].split(512)])
 r['splits'][name]={'n':len(d['y']),**metrics(z,d['y'])}
Path('sanity.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
