from pathlib import Path
import sys,json,gzip,re
sys.path.insert(0,str(Path.cwd()))
from lab import load_model,write

if __name__=='__main__':
 import torch
 from aha.model import decoder_layers,capture
 from safetensors.torch import save_file
 tok,m=load_model();layers=decoder_layers(m);n=len(layers)
 with gzip.open('outputs/base_fit32_4k/batch-0000.json.gz','rt') as f:rows=json.load(f)
 chosen=['fit_basic_arithmetic_easy_21','fit_basic_arithmetic_easy_30','fit_basic_arithmetic_easy_16','fit_basic_arithmetic_easy_4','fit_basic_arithmetic_medium_13','fit_basic_arithmetic_medium_9','fit_basic_arithmetic_medium_15','fit_basic_arithmetic_medium_18']
 store={};meta=[];summaries=[]
 for x in [r for r in rows if r['id'] in chosen]:
  text=x['text'];matches=list(re.finditer(r'(?m)^\d+\.\s+\*\*.*',text))
  k=next(i for i,s in enumerate(matches) if re.search(r'Perform|Step-by-Step Calculation',s.group()))
  a,b=matches[k].end(),matches[k+1].start()
  prompt=tok.encode(x['prompt'],add_special_tokens=False)
  # Token offsets of existing text; exact decode token_ids retained for context.
  ca=len(tok.encode(text[:a],add_special_tokens=False));cb=len(tok.encode(text[:b],add_special_tokens=False))
  end_id=tok.convert_tokens_to_ids('</think>');ts=x['token_ids'];end=ts.index(end_id) if end_id in ts else len(ts)
  la,lb=max(cb,end-768),end-256
  assert lb>la,(x['id'],ca,cb,la,lb)
  ids=torch.tensor([prompt+ts[:end]],device='cuda')
  with capture(m,range(n),what=('h','resid')) as states:
   out=getattr(m.model,"language_model",m.model)(input_ids=ids,use_cache=False,return_dict=True)
  prefix=len(prompt); phases={'calc':(prefix+ca,prefix+cb),'late':(prefix+la,prefix+lb),'prompt':(0,prefix)}
  normed=out.last_hidden_state[0]
  for phase,(p,q) in phases.items():
   for l in range(n):
    for what in ('h','resid'):
     store[f'{x["id"]}.{phase}.{l}.{what}']=states[l][what][p:q].float().mean(0).cpu()
   store[f'{x["id"]}.{phase}.final']=normed[p:q].float().mean(0).cpu()
  # Last-token logit for closure and selected hesitation tokens, including a representative late window.
  emb=m.get_output_embeddings().weight
  win=normed[prefix+la:prefix+lb:16].float()
  logits=win@emb.float().T
  tid=end_id
  summaries.append({'id':x['id'],'close_logit_mean':float(logits[:,tid].mean()),'max_logit_mean':float(logits.max(-1).values.mean()),'close_rank_mean':float((logits>logits[:,tid,None]).sum(-1).float().mean())})
  meta.append({'id':x['id'],'productive_chars':[a,b],'late_tokens':[la,lb],'end':end,'productive_text':text[a:b],'late_text':tok.decode(ts[la:lb])})
  print('captured',x['id'],summaries[-1],flush=True)
  del out,states,ids,normed,logits,win
 Path('evidence').mkdir(exist_ok=True)
 save_file(store,'evidence/phase_means.safetensors')
 write('evidence/phase_provenance.json',{'rows':meta,'logits':summaries,'selection':'8 manually named fit arithmetic traces with explicit calculation blocks; late windows end-768:end-256, excluding natural closing token'})
 # No fitted classifier: inspect a mean contrast orthogonal to productive and prompt means.
 contrast={};stats=[]
 for l in range(n):
  good=torch.stack([store[f'{i}.calc.{l}.h'] for i in chosen]);bad=torch.stack([store[f'{i}.late.{l}.h'] for i in chosen]);prompt=torch.stack([store[f'{i}.prompt.{l}.h'] for i in chosen])
  g=good.mean(0);p=prompt.mean(0);v=bad.mean(0)-g
  # Gram-Schmidt subtraction against two preservation means; no optimization.
  basis=[]
  for b in [g,p]:
   for q in basis:b=b-(b@q)*q
   if b.norm()>1e-6:basis.append(b/b.norm())
  for q in basis:v=v-(v@q)*q
  v=v/v.norm();W=layers[l].mlp.down_proj.weight.detach().float().cpu();writevec=W@v
  contrast[f'{l}.v']=v
  stats.append({'layer':l,'productive_projection':(good@v).tolist(),'late_projection':(bad@v).tolist(),'prompt_projection':(prompt@v).tolist(),'write_norm':float(writevec.norm()),'input_fraction_late':float(((bad@v)/bad.norm(dim=1)).mean()),'write_norm_relative_mean_resid':float(writevec.norm()*(bad@v).mean()/torch.stack([store[f'{i}.late.{l}.resid'] for i in chosen]).mean(0).norm())})
 save_file(contrast,'evidence/phase_directions.safetensors');write('evidence/phase_statistics.json',stats)
 print(json.dumps(stats,indent=2),flush=True)
