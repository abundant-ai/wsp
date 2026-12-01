"""Local fixed-edit evaluation; no cloud provisioning or agent discovery."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LABS={'qwen':'qwen_lab','gym':'gym_lab','gemma':'gemma_lab'}

def command(args,cwd):subprocess.run([sys.executable,*map(str,args)],cwd=cwd,check=True)
def patch(kind,lab):
 out=lab/'patches'/f'public-replay-{kind}.safetensors'
 if out.exists():
  from replay_patch import digest
  from safetensors.torch import load_file
  expected=json.loads((ROOT/'recipes/expected_tensors.json').read_text())[kind]
  state=load_file(str(out));assert state.keys()==expected.keys()
  assert all(digest(v)==expected[k]['tensor_sha256']for k,v in state.items())
 else:command([ROOT/'replay_patch.py',kind,'--model-dir',lab/'models/original','--output',out],ROOT)
 return out

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',choices=LABS);p.add_argument('--prepare',action='store_true');p.add_argument('--arm');p.add_argument('--budget',type=int);p.add_argument('--limit',type=int);p.add_argument('--output',type=Path);a=p.parse_args()
 lab=ROOT/LABS[a.experiment]
 if a.prepare:
  command(['prepare_model.py'],lab)
  if not a.arm:return
 if not (lab/'models/base/model.safetensors').exists():p.error('Run --prepare first')
 arms=['original','noop','edited']if a.experiment=='gemma'else ['base_thinking','base_nonthinking','edited_thinking']+(['legacy_thinking']if a.experiment=='gym'else [])
 if a.arm not in arms:p.error('--arm must be one of '+', '.join(arms))
 budget=a.budget or (32768 if a.experiment=='qwen'else 8192)
 allowed={'qwen':[32768],'gym':[8192,32768],'gemma':[8192,28672]}[a.experiment]
 if budget not in allowed:p.error(f'Published budgets for {a.experiment}: {allowed}')
 if a.limit is not None and a.limit<1:p.error('--limit must be positive')
 if a.output is None:p.error('Choose a new --output directory to preserve existing results')
 out=a.output.resolve()
 if out.exists():p.error('Output already exists; choose a fresh directory')
 records=json.loads((lab/'test.json').read_text())
 if a.experiment=='gym'and budget==32768:
  records=[r for t in sorted({r['task']for r in records})for level in ['easy','medium']for r in [r for r in records if r['task']==t and r['level']==level][:16]]
 if a.experiment=='gemma'and budget==28672:
  allrows=records;records=[]
  for task in sorted({r['task']for r in allrows}):
   levels=sorted({r['level']for r in allrows if r['task']==task})
   for level in levels:records += [r for r in allrows if r['task']==task and r['level']==level][:32//len(levels)]
 if a.limit:records=records[:a.limit]
 selected=None
 if a.arm in ['edited','edited_thinking']:selected=patch(a.experiment,lab)
 elif a.arm=='legacy_thinking':selected=patch('qwen',lab)
 elif a.arm=='noop':
  from safetensors import safe_open
  from safetensors.torch import save_file
  selected=lab/'patches/public-noop.safetensors';selected.parent.mkdir(exist_ok=True)
  with safe_open(str(lab/'models/base/model.safetensors'),framework='pt')as f:state={'model.layers.18.mlp.down_proj.weight':f.get_tensor('model.layers.18.mlp.down_proj.weight')}
  save_file(state,str(selected))
  sys.path.insert(0,str(lab));from model import build_checkpoint
  from lab import sha
  target=lab/'models'/('candidate-'+sha(selected)[:16]);build_checkpoint(lab/'models/original',target,selected)
  assert sha(target/'model.safetensors')==sha(lab/'models/base/model.safetensors')
 mode='native'if a.experiment=='gemma'else ('nonthinking'if a.arm=='base_nonthinking'else 'thinking')
 request={'name':a.arm,'rows':records,'patch':str(selected)if selected else None,'mode':mode,'max_tokens':budget,'seed':0}
 out.mkdir(parents=True);req=out/'request.json';req.write_text(json.dumps(request,indent=2)+'\n')
 command(['generate.py',req,'--output',out],lab)
 print(f'Completed {len(records)} questions; compare within the same budget, batch order, engine and sampling settings.')
if __name__=='__main__':main()
