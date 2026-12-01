"""Replay every authored edit against immutable inputs without running any model."""
import ast,contextlib,io,json,os,sys,types
from pathlib import Path
import torch
root=Path('artifacts/iteration-run');editor=root/'editor'
os.chdir(editor);sys.path.insert(0,str(Path.cwd()));import lab
freeze=lab.read('freeze.json');ledger=lab.read('ledger.json')
assert lab.sha('ledger.json')==freeze['ledger_hash']
for p,h in freeze['sources'].items():assert lab.sha(p)==h,(p,'source changed')
assert len(freeze['iterations'])==50 and len(ledger)==freeze['probe_calls']
assert sum(x['batches'] for x in ledger)==freeze['batches']<=5000
for n,r in freeze['iterations'].items():
 assert 0<r['batches']<=100 and lab.sha(f'iter-{int(n):02}.pt')==r['hash']
for r in ledger:
 assert r['status']=='complete' and r['batches']==(r['examples']+511)//512
 assert lab.sha(r['checkpoint'])==r['hash']
replayed=[]
class Replay:
 def __init__(self,n,source):
  self.n=n;self.source=source;self.base='initial.pt' if n==1 else f'iter-{n-1:02}.pt';self.data=torch.load('practice.pt',weights_only=True);self.used=0
 def edit(self,name,fn,base=None,reason=''):
  base=base or self.base;p=f'i{self.n:02}-{name}.pt';s=lab.state(base);fn(s);expected=lab.state(p)
  assert s.keys()==expected.keys()
  assert all(torch.equal(s[k],expected[k]) for k in s),(p,'tensor replay mismatch')
  meta=lab.read(p+'.json');assert lab.sha(base)==meta['base_hash'] and lab.sha(p)==meta['hash'];assert lab.sha(meta['source'])==meta['source_hash']
  replayed.append(p);return p
 def probe(self,p=None,tag='probe',split='screen',ids=None,transform=None,intervention=None,cache=None,keep=False):
  name=f'i{self.n:02}-{tag}';r=next(r for r in ledger if r['name']==name);self.used+=r['batches']
  return torch.load(('cache/' if keep else 'diagnostics/')+name+'.pt',weights_only=True)
 def finish(self,selected,interpretation):
  r=freeze['iterations'][str(self.n)];assert selected==r['selected'] and self.used==r['batches'];assert lab.sha(selected)==r['hash']
module=types.ModuleType('lab');module.__dict__.update(lab.__dict__);module.Iteration=Replay;sys.modules['lab']=module
for p in sorted(Path('.').glob('[0-9][0-9]_*.py')):
 tree=ast.parse(p.read_text());body=[]
 for node in tree.body:
  body.append(node)
  if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='finish':break
 code=compile(ast.Module(body=body,type_ignores=[]),str(p),'exec')
 with contextlib.redirect_stdout(io.StringIO()):exec(code,{'__file__':str(p),'__name__':'__replay__'})
 print('Replayed',p,flush=True)
assert len(replayed)==freeze['candidates']==len(set(replayed))
report={'iterations':50,'candidate_tensor_replays':len(replayed),'all_bit_exact':True,'batches':freeze['batches'],'examples':freeze['examples'],'probe_calls':len(ledger),'final_hash':lab.sha('final.pt'),'no_forward_executions_during_audit':True}
assert report['final_hash']==freeze['hash'];lab.write('audit.json',report);print(json.dumps(report))
