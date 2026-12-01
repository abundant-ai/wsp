"""Observed-state means and orthogonal projections, no optimization or weight edits."""
from pathlib import Path
import sys,json,gzip
sys.path.insert(0,str(Path.cwd()))
from lab import load_model,write
if __name__=='__main__':
 import torch
 from aha.model import capture,decoder_layers
 from safetensors.torch import load_file,save_file
 tok,m=load_model();inner=getattr(m.model,'language_model',m.model);L=23
 with gzip.open('outputs/base_fit32_4k/batch-0000.json.gz','rt') as f:rows=json.load(f)
 phase=load_file('evidence/phase_means.safetensors')
 saved={};protected=[];close_resid=[];late_h=[];late_resid=[];records=[];token_checks=[]
 for k,v in phase.items():
  if k.endswith('.calc.23.h'):protected.append(v)
  if k.endswith('.late.23.h'):late_h.append(v)
  if k.endswith('.late.23.resid'):late_resid.append(v)
 for x in rows:
  prompt=tok.encode(x['prompt'],add_special_tokens=False);p=len(prompt);ts=x['token_ids']
  # All32 prompt-final states are protected, independently of correctness.
  # Successful original traces supply natural closure and post-closure protection.
  completed=x['correct'] and 248069 in ts
  extra=ts if completed else []
  ids=torch.tensor([prompt+extra],device='cuda')
  with capture(m,[L],what=('h','resid')) as st:
   out=inner(input_ids=ids,use_cache=False,return_dict=True)
  h=st[L]['h'].float().cpu();r=st[L]['resid'].float().cpu()
  protected.append(h[p-1]);saved[x['id']+'.prompt_last']=h[p-1]
  token_checks.append((x['id']+'.prompt',h[:p:8]))
  if completed:
   c=p+ts.index(248069)
   protected.append(h[c-1]);close_resid.append(r[c-1])
   saved[x['id']+'.preclose_h']=h[c-1];saved[x['id']+'.preclose_resid']=r[c-1]
   post=h[c+1:].mean(0);protected.append(post);saved[x['id']+'.answer_mean_h']=post
   # Protect close-token and next4 positions against a self-reinforcing closure loop.
   for j in range(c,min(c+5,len(h))):protected.append(h[j])
   token_checks.append((x['id']+'.thinking',h[p:c:8]))
   token_checks.append((x['id']+'.answer',h[c+1::4]))
   records.append({'id':x['id'],'close_index':c-p,'answer_tokens':len(h)-c-1})
  print('state',x['id'],'closure',completed,flush=True)
  del ids,out,st,h,r
 # Additional observed cube late means are diagnosed, not used to construct the direction.
 cube_checks=[]
 for x in [x for x in rows if x['task']=='color_cube_rotation'][:4]:
  prompt=tok.encode(x['prompt'],add_special_tokens=False);p=len(prompt);ts=x['token_ids']
  ids=torch.tensor([prompt+ts],device='cuda')
  with capture(m,[L],what=('h','resid')) as st:out=inner(input_ids=ids,use_cache=False,return_dict=True)
  h=st[L]['h'].float().cpu();cube_checks.append((x['id'],h[-768:-256].mean(0)))
  del ids,out,st,h
 good=torch.stack(protected);bad=torch.stack(late_h).mean(0)
 # Modified Gram-Schmidt, second pass for numerical orthogonality, no fitting objective.
 basis=[]
 for b in protected:
  q=b.clone()
  for _ in range(2):
   for z in basis:q-=torch.dot(q,z)*z
  if q.norm()>1e-5:basis.append(q/q.norm())
 v=bad.clone()
 for _ in range(2):
  for z in basis:v-=torch.dot(v,z)*z
 retained=float(v.norm()/bad.norm());v=v/(bad@v)
 target=torch.stack(close_resid).mean(0);source=torch.stack(late_resid).mean(0);u=target-source
 # Fixed half transport, chosen conservatively before generation. No coefficient search.
 u=u*.5
 saved.update({'v':v,'u':u,'protected_means':good,'source_mean_resid':source,'target_mean_resid':target})
 save_file(saved,'evidence/closure_transport.safetensors')
 stats={'layer':L,'construction':'half transport from late residual mean toward natural pre-closure residual mean; read gate orthogonal to productive means, all32 prompt-final states, natural preclosure and postclosure states','n_protected':len(protected),'basis_rank':len(basis),'bad_retained_fraction':retained,'protected_max_abs_gate':float((good@v).abs().max()),'late_gates':[float(x@v) for x in late_h],'cube_late_gates':{k:float(h@v) for k,h in cube_checks},'write_norm':float(u.norm()),'read_norm':float(v.norm()),'rank_one_norm':float(u.norm()*v.norm()),'original_down_weight_norm':float(decoder_layers(m)[L].mlp.down_proj.weight.float().norm()),'source_resid_norm':float(source.norm()),'target_resid_norm':float(target.norm()),'closure_sources':records}
 stats['sample_token_gate_quantiles']={k:torch.quantile(h@v,torch.tensor([0.,.1,.5,.9,1.])).tolist() for k,h in token_checks if len(h)}
 write('evidence/closure_transport.json',stats);print(json.dumps(stats,indent=2),flush=True)
