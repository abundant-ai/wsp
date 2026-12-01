"""Parse the released rounded actor and the documented numeric-only edit DSL."""
import ast,re,pathlib,hashlib,json
import numpy as np
SHAPES={'embed.W':(679,128),'embed.b':(128,)}
for i in range(5):SHAPES[f'actor{i}.W']=(128,128);SHAPES[f'actor{i}.b']=(128,)
SHAPES.update({'actor_head.W':(128,16),'actor_head.b':(16,)})
def validate(state):
 assert set(state)==set(SHAPES)
 for k,shape in SHAPES.items():assert state[k].shape==shape and state[k].dtype in (np.float32,np.float64) and np.isfinite(state[k]).all(),k
 assert sum(a.size for a in state.values())==171664
 return state
def load(path):
 with np.load(path,allow_pickle=False) as f:return validate({k:f[k] for k in f.files})
def from_prompt(path):
 text=pathlib.Path(path).read_text();text=text[text.index('THE WEIGHTS (complete actor).'):]
 pat=re.compile(r'(?m)^((?:embed|actor[0-4]|actor_head)\.[Wb]) \(([^)]+)\), scale ([^:]+):[^\n]*\n');matches=list(pat.finditer(text));out={}
 for i,m in enumerate(matches):
  name,shape,scale=m.groups();shape=tuple(int(x.strip()) for x in shape.split('x'));chunk=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
  if len(shape)==2:
   rows=[]
   for line in chunk.splitlines():
    if not line.strip():continue
    idx,nums=line.split(':',1);assert int(idx)==len(rows);rows.append([int(x) for x in nums.split()])
   arr=np.asarray(rows,dtype=np.float64)
  else:arr=np.asarray([int(x) for x in chunk.split()],dtype=np.float64)
  assert arr.shape==shape;out[name]=arr*float(scale)
 return validate(out)
def index(text,shape):
 parts=text.split(',');assert len(parts)==len(shape);result=[]
 for p,n in zip(parts,shape):
  p=p.strip()
  if ':' in p:
   q=p.split(':');assert len(q)==2;a=int(q[0]) if q[0] else 0;b=int(q[1]) if q[1] else n;assert 0<=a<=b<=n;result.append(slice(a,b))
  else:v=int(p);assert 0<=v<n;result.append(v)
 return tuple(result)
def apply(base,answer):
 blocks=re.findall(r'```edits\s*\n(.*?)```',answer,re.S);assert blocks,'No edits block';code=blocks[-1];statements=[];pending=''
 for line in code.splitlines():
  line=line.split('#',1)[0].strip()
  if not line:continue
  pending+=' '+line
  if pending.count('[')==pending.count(']'):statements.append(pending.strip());pending=''
 assert not pending,'Unclosed edit'
 out={k:v.copy() for k,v in base.items()};records=[]
 for line in statements:
  if line.startswith('ZERO '):
   name=line[5:].strip();assert name in out;out[name].fill(0);records.append({'statement':line,'applied':True});continue
  m=re.fullmatch(r'((?:embed|actor[0-4]|actor_head)\.[Wb])\[([^]]+)\]\s*(=|\+=|-=|\*=)\s*(.+)',line);assert m,line
  name,idx,op,rhs=m.groups();ix=index(idx,out[name].shape);val=np.asarray(ast.literal_eval(rhs),dtype=out[name].dtype);assert np.isfinite(val).all() and (np.abs(val)<=1e6).all()
  if op=='=':out[name][ix]=val
  elif op=='+=':out[name][ix]+=val
  elif op=='-=':out[name][ix]-=val
  elif op=='*=':out[name][ix]*=val
  records.append({'statement':line,'applied':True})
 validate(out);changed={k:int(np.count_nonzero(out[k]!=base[k])) for k in out};return out,{'statements':records,'statement_count':len(records),'changed':changed,'total_changed':sum(changed.values()),'fraction_changed':sum(changed.values())/171664}
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--prompt',required=True);p.add_argument('--output',required=True);p.add_argument('--answer');a=p.parse_args();s=from_prompt(a.prompt);r={'prompt_sha256':sha(a.prompt)}
 if a.answer:s,edit=apply(s,pathlib.Path(a.answer).read_text());r.update(edit);r['answer_sha256']=sha(a.answer)
 pathlib.Path(a.output).parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**s);r['checkpoint_sha256']=sha(a.output);pathlib.Path(a.output+'.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='statements'},indent=2))
