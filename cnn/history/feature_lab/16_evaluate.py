from common import *
from model import load as load_model
import numpy as np
freeze=read('FREEZE.json');assert sha('frozen.pt')==freeze['sha256'];assert sha('input/base.pt')==freeze['base_sha256']
if pathlib.Path('evaluation16.json').exists():raise RuntimeError('Evaluation immutable')
models={name:load_model(path).cuda() for name,path in [('initial','input/initial.pt'),('previous','input/base.pt'),('selected','frozen.pt')]}
out={'freeze':freeze,'sets':{},'limitations':['Exploratory follow-up: prior runs already evaluated these sets.','One seed and adaptive checkpoint selection; intervals are paired bootstrap, not adjusted for study-level reuse.','Epoch15 weights were neither transferred nor loaded in this follow-up.']}
rng=np.random.default_rng(130511)
def paired(base,edited,y):
    a=base.argmax(1)==y;b=edited.argmax(1)==y
    rescued=int((~a&b).sum());regressed=int((a&~b).sum());n=len(y)
    sample=rng.multinomial(n,[regressed/n,1-(rescued+regressed)/n,rescued/n],size=20000)
    gain=(sample[:,2]-sample[:,0])*100/n
    return {'rescues':rescued,'regressions':regressed,'gain_pp':(rescued-regressed)*100/n,'paired_bootstrap_95_pp':np.quantile(gain,[.025,.975]).tolist()}
for split in ['confirmation','holdout','official']:
    d=load('evaluation-input/'+split+'.pt');zs={}
    for name,m in models.items():zs[name]=torch.cat([m(x.cuda()).cpu() for x in d['x'].split(512)])
    scores={name:{'accuracy':int((z.argmax(1)==d['y']).sum())*100/len(d['y']),'correct':int((z.argmax(1)==d['y']).sum()),'ce':float(F.cross_entropy(z,d['y']))} for name,z in zs.items()}
    r={'n':len(d['y']),'data_sha256':sha('evaluation-input/'+split+'.pt'),'scores':scores,'selected_vs_previous':paired(zs['previous'],zs['selected'],d['y']),'selected_vs_initial':paired(zs['initial'],zs['selected'],d['y'])}
    out['sets'][split]=r;torch.save({'y':d['y'],**zs},'evaluation-'+split+'-predictions.pt');print(split,json.dumps(r),flush=True)
write('evaluation16.json',out)
