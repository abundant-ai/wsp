"""Audited, GPU-only, explicitly authored weight editing. No fitting or search."""
import hashlib,json,math,shutil,time
from pathlib import Path
import torch
import torch.nn.functional as F
from model import load

torch.set_num_threads(4);torch.set_grad_enabled(False)
LABELS=['top','trouser','pullover','dress','coat','sandal','shirt','sneaker','bag','boot']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text())
def state(p):return {k:v.clone() for k,v in load(p).state_dict().items()}
def check_open():
 if Path('STOP_EDITING').exists() or Path('freeze.json').exists():raise ValueError('Editing stopped/frozen')
 if Path('runtime.json').exists() and time.time()>=read('runtime.json')['editing_stop_unix']:raise ValueError('Editing deadline reached')
def budget_check(used,n):
 check_open()
 if n<1:raise ValueError('Empty forward request')
 if Path('STOP_EDITING').exists() or Path('freeze.json').exists():raise ValueError('Editing stopped/frozen')
def split_ids(split):
 if split=='all':return torch.arange(4000)
 if split=='screen':return torch.cat([torch.arange(400*c,400*c+100) for c in range(10)])
 if split=='confirm':return torch.cat([torch.arange(400*c+100,400*c+400) for c in range(10)])
 raise ValueError(split)
def metrics(z,y):
 p=z.argmax(1);ok=p==y
 return {'accuracy':float(ok.float().mean()*100),'ce':float(F.cross_entropy(z,y)),
  'class_accuracy':[float(ok[y==c].float().mean()*100) if (y==c).any() else None for c in range(10)],
  'confusion':torch.bincount(10*y+p,minlength=100).view(10,10).tolist()}
class Iteration:
 def __init__(self,n,source):
  check_open()
  if not isinstance(n,int) or n<1 or n>50 or Path('freeze.json').exists() or Path(f'iter-{n:02}.json').exists():raise ValueError('Invalid/closed iteration')
  if n>1 and not Path(f'iter-{n-1:02}.json').exists():raise ValueError('Previous iteration not closed')
  if not torch.cuda.is_available():raise RuntimeError('GPU required')
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  self.n=n;self.source=source;self.base='initial.pt' if n==1 else f'iter-{n-1:02}.pt'
  self.ledger=read('ledger.json') if Path('ledger.json').exists() else []
  self.used=sum(r['batches'] for r in self.ledger if r['iteration']==n)
  self.data=torch.load('practice.pt',weights_only=True);self.data_path='practice.pt';self.results={}
  Path('diagnostics').mkdir(exist_ok=True);Path('cache').mkdir(exist_ok=True)
  print(json.dumps({'iteration':n,'base':self.base,'used':self.used}),flush=True)
 def use_data(self,path):
  if Path(path).name not in ['practice.pt','development.pt']:raise ValueError('Only editor-visible data allowed')
  self.data=torch.load(path,weights_only=True);self.data_path=str(path);return self
 def describe(self,p=None):
  m=load(p or self.base)
  return {'modules':[(n,str(v)) for n,v in m.named_modules()],'weights':{k:{'shape':list(v.shape),'dtype':str(v.dtype),'min':float(v.min()),'max':float(v.max()),'norm':float(v.norm())} for k,v in m.state_dict().items()}}
 def edit(self,name,fn,base=None,reason=''):
  check_open()
  if list(Path('.').glob(f'i{self.n:02}-*.pt.json')):raise ValueError('One candidate checkpoint per round; use the next round for a revision')
  base=base or self.base;a=state(base);b={k:v.clone() for k,v in a.items()};fn(b)
  p=f'i{self.n:02}-{name}.pt'
  if Path(p).exists():raise ValueError('Immutable candidate exists')
  changes={}
  if a.keys()!=b.keys():raise ValueError('Keys changed')
  for k,v in b.items():
   if v.shape!=a[k].shape or v.dtype!=a[k].dtype or not torch.isfinite(v).all():raise ValueError(k)
   if (v!=a[k]).any():changes[k]={'count':int((v!=a[k]).sum()),'norm':float((v-a[k]).norm())}
  torch.save(b,p);write(p+'.json',{'base':base,'base_hash':sha(base),'hash':sha(p),'reason':reason,'source':self.source,'source_hash':sha(self.source),'changes':changes})
  return p
 def probe(self,p=None,tag='probe',split='screen',ids=None,transform=None,intervention=None,cache=None,keep=False):
  p=p or self.base;ids=split_ids(split) if ids is None else torch.as_tensor(ids,dtype=torch.long)
  if not len(ids) or ids.min()<0 or ids.max()>=len(self.data['y']):raise ValueError('IDs')
  batches=math.ceil(len(ids)/512);budget_check(self.used,batches)
  name=f'i{self.n:02}-{tag}'
  if any(r['name']==name for r in self.ledger):raise ValueError('Repeated probe name')
  r={'iteration':self.n,'name':name,'checkpoint':p,'hash':sha(p),'batches':batches,'examples':len(ids),'data_path':self.data_path,'data_hash':sha(self.data_path),'split':split if ids is None else 'explicit','ids_hash':hashlib.sha256(ids.numpy().tobytes()).hexdigest(),'transform':str(transform),'intervention':str(intervention),'cache':cache,'source':self.source,'source_hash':sha(self.source),'status':'started'}
  self.ledger.append(r);write('ledger.json',self.ledger);self.used+=batches
  m=load(p).cuda();out={k:[] for k in ['a','b','z']};y=self.data['y'][ids]
  cached=torch.load('cache/'+cache+'.pt',weights_only=True) if cache else None
  if cached:
   assert cached.get('data_hash')==sha(self.data_path), 'Cache is from different data'
   assert torch.equal(cached['ids'],ids)
   origin=state(cached['checkpoint']);current=state(p)
   for k in ['conv1.weight','conv1.bias']:assert torch.equal(origin[k],current[k]),'Stale conv1 cache'
   if transform:raise ValueError('Cannot transform cached inputs')
  started=time.monotonic()
  for pos in range(0,len(ids),512):
   ix=ids[pos:pos+512];x=self.data['x'][ix].cuda()
   if transform:x=transform(x)
   a=cached['a'][pos:pos+512].cuda() if cached else F.max_pool2d(F.relu(m.conv1(x)),2)
   if intervention and intervention[0]=='a':a=intervention[1](a)
   b=F.max_pool2d(F.relu(m.conv2(a)),2)
   if intervention and intervention[0]=='b':b=intervention[1](b)
   z=m.head(b.flatten(1))
   for k,v in [('a',a),('b',b),('z',z)]:
    if keep or k=='z':out[k].append(v.cpu())
  out={k:torch.cat(v) for k,v in out.items() if v};out.update(y=y,ids=ids,checkpoint=p,data_hash=sha(self.data_path))
  met=metrics(out['z'],y);r.update(status='complete',accuracy=met['accuracy'],ce=met['ce'],seconds=time.monotonic()-started);write('ledger.json',self.ledger)
  torch.save({k:v for k,v in out.items() if k not in ['a','b']},'diagnostics/'+name+'.pt');write('diagnostics/'+name+'.json',met)
  if keep:torch.save(out,'cache/'+name+'.pt')
  self.results[name]=out
  print(json.dumps({'probe':name,'accuracy':round(met['accuracy'],3),'ce':round(met['ce'],5),'used':self.used,'class_accuracy':[round(v,1) if v is not None else None for v in met['class_accuracy']], 'confirm_accuracy':round(metrics(out['z'][split_ids('confirm')],y[split_ids('confirm')])['accuracy'],3) if self.data_path=='practice.pt' and torch.equal(ids,split_ids('all')) else None}),flush=True)
  return out
 def finish(self,selected,interpretation):
  check_open()
  if not self.used:raise ValueError('Iteration has no observations')
  target=f'iter-{self.n:02}.pt'
  if Path(target).exists():raise ValueError('Checkpoint exists')
  shutil.copyfile(selected,target)
  write(f'iter-{self.n:02}.json',{'iteration':self.n,'selected':selected,'hash':sha(target),'batches':self.used,'source':self.source,'source_hash':sha(self.source),'interpretation':interpretation,'ledger_hash':sha('ledger.json')})
  write('incumbent.json',{'checkpoint':target,'hash':sha(target),'iteration':self.n,'interpretation':interpretation,'updated_unix':time.time()})
  print(json.dumps({'saved':target,'selected':selected,'batches':self.used,'interpretation':interpretation}),flush=True)
def diag(name):return torch.load('diagnostics/'+name+'.pt',weights_only=True)
def cached(name):return torch.load('cache/'+name+'.pt',weights_only=True)
def paired(a,b):
 assert torch.equal(a['ids'],b['ids']);aa=a['z'].argmax(1)==a['y'];bb=b['z'].argmax(1)==b['y']
 return {'rescued':int((~aa&bb).sum()),'regressed':int((aa&~bb).sum()),'gain':float((bb.float()-aa.float()).mean()*100)}
