import hashlib,json,time,pathlib,torch
import torch.nn.functional as F
from model import load as load_model
torch.set_num_threads(4);torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,d):
    p=pathlib.Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def guard():
    if pathlib.Path('FREEZE.json').exists():raise RuntimeError('Frozen')
    if time.time()>=read('runtime.json')['editing_stop_unix']:raise RuntimeError('Editing deadline')
def record(kind,n,source,detail):
    p=pathlib.Path('ledger.json');r=read(p) if p.exists() else []
    r.append({'kind':kind,'examples':n,'source':str(source),'source_sha256':sha(source),'detail':detail,'unix':time.time()});write(p,r)
def shift(x,dy=0,dx=0):
    p=F.pad(x,(1,1,1,1));return p[:,:,1-dy:29-dy,1-dx:29-dx]
def transform(x,name):
    if name=='clean':return x
    if name=='left':return shift(x,dx=-1)
    if name=='right':return shift(x,dx=1)
    if name=='up':return shift(x,dy=-1)
    if name=='down':return shift(x,dy=1)
    if name=='dim':return x*.8
    if name=='bright':return (x*1.2).clamp(0,1)
    if name=='mirror':return x.flip(-1)
    raise ValueError(name)
def dataset(name):
    if name=='practice':d=load('input/practice.pt');ids=torch.arange(len(d['y']))
    else:
        d=load('input/development.pt');split=load('input/split.pt');ids=split['derive'][:4096] if name=='discovery' else split[name]
    return {'x':d['x'][ids],'y':d['y'][ids],'ids':ids}
def forward(m,x,view='clean',keep=False,patch=None):
    guard();out={k:[] for k in (['pre1','a','pre2','b','z'] if keep else ['z'])}
    for xx in x.split(512):
        guard();xx=transform(xx.cuda(),view);pre1=m.conv1(xx);a=F.max_pool2d(F.relu(pre1),2)
        if patch:a=patch('a',a)
        pre2=m.conv2(a);b=F.max_pool2d(F.relu(pre2),2)
        if patch:b=patch('b',b)
        z=m.head(b.flatten(1))
        for k in out:out[k].append({'pre1':pre1,'a':a,'pre2':pre2,'b':b,'z':z}[k].cpu())
    return {k:torch.cat(v) for k,v in out.items()}
def metrics(z,y,base=None):
    ok=z.argmax(1)==y;r={'n':len(y),'correct':int(ok.sum()),'accuracy':float(ok.double().mean()*100),'ce':float(F.cross_entropy(z,y))}
    if base is not None:
        old=base.argmax(1)==y;r.update(rescues=int((~old&ok).sum()),regressions=int((old&~ok).sum()),gain_pp=float((ok.double()-old.double()).mean()*100))
    return r
def save_candidate(name,state,reason,source):
    guard();base=load('input/base.pt');assert state.keys()==base.keys()
    for k,v in state.items():assert v.shape==base[k].shape and v.dtype==base[k].dtype and torch.isfinite(v).all()
    p=pathlib.Path('candidates')/(name+'.pt');p.parent.mkdir(exist_ok=True);assert not p.exists();torch.save(state,p)
    write(p.with_suffix('.json'),{'reason':reason,'source':str(source),'source_sha256':sha(source),'checkpoint_sha256':sha(p),'base_sha256':sha('input/base.pt'),'changed':{k:int((v!=base[k]).sum()) for k,v in state.items()},'unix':time.time()})
    return p
