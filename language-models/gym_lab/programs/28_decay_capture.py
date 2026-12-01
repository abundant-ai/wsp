"""Measure original recurrent decay on fit contexts, without changing activations or weights."""
from pathlib import Path
import sys,json,gzip,math
sys.path.insert(0,str(Path.cwd()))
from lab import load_model,write
if __name__=='__main__':
 import torch
 from torch.nn import functional as F
 tok,m=load_model();inner=getattr(m.model,'language_model',m.model)
 rows=json.load(gzip.open('outputs/base_fit32_4k/batch-0000.json.gz','rt'));groups={}
 for x in rows:groups.setdefault((x['task'],x['level']),[]).append(x)
 selected=[x for g in sorted(groups) for x in groups[g][:2]]
 seen={};handles=[]
 for l,layer in enumerate(inner.layers):
  if not hasattr(layer,'linear_attn'):continue
  a=layer.linear_attn
  def hook(mod,args,out,l=l,a=a):
   decay=a.A_log.float().exp()*F.softplus(out.detach().float()+a.dt_bias.float())
   half=math.log(2)/decay.clamp_min(1e-12)
   seen[l]={'half_life_quantiles':torch.quantile(half.flatten(),torch.tensor([0,.1,.5,.9,.99,1],device=half.device)).cpu().tolist(),'per_head_median':half.reshape(-1,half.shape[-1]).median(0).values.cpu().tolist(),'A_log':a.A_log.float().cpu().tolist(),'dt_bias':a.dt_bias.float().cpu().tolist()}
  handles.append(a.in_proj_a.register_forward_hook(hook))
 records=[]
 for x in selected:
  seen.clear();prefix=tok.encode(x['prompt'],add_special_tokens=False);ids=torch.tensor([prefix+x['token_ids'][:1024]],device='cuda')
  inner(input_ids=ids,use_cache=False,return_dict=True)
  records.append({'id':x['id'],'task':x['task'],'level':x['level'],'context':'original fixed prompt plus first1024 baseline generated tokens','layers':dict(seen)})
 for h in handles:h.remove()
 write('evidence/decay_capture.json',{'definition':'Scalar exponential decay half-life ln2/(exp(A_log)*softplus(a+dt_bias)), ignoring content update and full-attention reinjection. Descriptive only, not a complete memory measure.','records':records})
 for x in records:
  print(x['id'],{l:z['half_life_quantiles'] for l,z in x['layers'].items() if l>=16},flush=True)
