"""Final comparison after frozen selection; no edits or reselection."""
from common import *
import numpy as np
f=read('FREEZE.json');assert sha('edited-cnn.pt')==f['edited_checkpoint_sha256'];assert sha('input/base.pt')==f['base_sha256'];assert sha('model.py')==f['architecture_source_sha256'];assert not pathlib.Path('final-evaluation.json').exists()
base=load_model('input/base.pt').cuda();edited=load_model('edited-cnn.pt').cuda();rng=np.random.default_rng(14112026);report={'freeze':f,'sets':{},'source_sha256':sha(__file__)}
for name in ['confirmation','holdout','official']:
 d=load('evaluation-input/'+name+'.pt');z=[];zz=[]
 for x in d['x'].split(512):
  x=x.cuda();z.append(base(x).cpu());zz.append(edited(x).cpu())
 z=torch.cat(z);zz=torch.cat(zz);y=d['y'];r=metrics(zz,y,z);r['base']=metrics(z,y);n=len(y);rescues=r['rescues'];regressions=r['regressions'];draw=rng.multinomial(n,[regressions/n,1-(rescues+regressions)/n,rescues/n],size=20000);gain=(draw[:,2]-draw[:,0])*100/n;r['paired_bootstrap_95_pp']=np.quantile(gain,[.025,.975]).tolist();r['per_class']={str(c):metrics(zz[y==c],y[y==c],z[y==c]) for c in range(10)};r['data_sha256']=sha('evaluation-input/'+name+'.pt');report['sets'][name]=r
 torch.save({'base_logits':z,'edited_logits':zz,'y':y},'final-'+name+'-predictions.pt');print(name,json.dumps({k:v for k,v in r.items() if k!='per_class'}),flush=True)
assert sha('edited-cnn.pt')==f['edited_checkpoint_sha256'];write('final-evaluation.json',report)
