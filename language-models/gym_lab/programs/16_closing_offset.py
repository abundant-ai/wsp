"""Forward-only broad hidden-state mean and small additive closing-row direction."""
from pathlib import Path
import sys,json,gzip
sys.path.insert(0,str(Path.cwd()))
from lab import load_model,write
if __name__=='__main__':
 import torch
 from safetensors.torch import load_file,save_file
 tok,m=load_model();inner=getattr(m.model,'language_model',m.model)
 phase=load_file('evidence/phase_means.safetensors');states=[];prompt_states=[];answers=[]
 with gzip.open('outputs/base_fit32_4k/batch-0000.json.gz','rt') as f:rows=json.load(f)
 for x in rows:
  p=tok.encode(x['prompt'],add_special_tokens=False);ts=x['token_ids'];complete=x['correct'] and 248069 in ts
  ids=torch.tensor([p+(ts if complete else [])],device='cuda')
  out=inner(input_ids=ids,use_cache=False,return_dict=True);h=out.last_hidden_state[0].float().cpu()
  prompt_states.append(h[len(p)-1]);states.append((x['id']+'.prompt',h[len(p)-1]))
  if complete:
   c=len(p)+ts.index(248069);states.append((x['id']+'.preclose',h[c-1]));answers.append(h[c+1:].mean(0))
   for j in range(c,min(c+3,len(h))):states.append((x['id']+f'.afterclose{j-c}',h[j]))
  print('captured offset state',x['id'],flush=True)
  del ids,out,h
 calc=[v for k,v in phase.items() if k.endswith('.calc.final')];late=[v for k,v in phase.items() if k.endswith('.late.final')]
 groups={'calculation':torch.stack(calc).mean(0),'reconsideration':torch.stack(late).mean(0),'prompt':torch.stack(prompt_states).mean(0),'answer':torch.stack(answers).mean(0)}
 mu=torch.stack(list(groups.values())).mean(0)
 e=m.get_output_embeddings().weight[248069].detach().float().cpu()
 q=mu-(mu@e)/(e@e)*e
 delta=2.0*q/(mu@q) # fixed desired mean offset +2, not a searched optimum
 save_file({'delta':delta,'mean_final_state':mu},'evidence/closing_offset.safetensors')
 H=torch.stack([h for k,h in states]).cuda();E=m.get_output_embeddings().weight.float();logits=H@E.T
 adds=H@delta.cuda();base=logits[:,248069];best=logits.max(-1).values
 report={'construction':'equal average of calculation, reconsideration, prompt-final, answer-final means; project off original closing embedding; scale for fixed +2 mean readout offset','delta_norm':float(delta.norm()),'original_row_norm':float(e.norm()),'relative_row_delta':float(delta.norm()/e.norm()),'orthogonality_to_original_row':float(delta@e),'group_offsets':{k:float(h@delta) for k,h in groups.items()},'state_checks':[{'state':name,'original_close_logit':float(base[j]),'original_max_logit':float(best[j]),'offset':float(adds[j]),'remaining_margin_to_max':float(best[j]-base[j]-adds[j])} for j,(name,h) in enumerate(states)]}
 write('evidence/closing_offset.json',report);print(json.dumps(report,indent=2),flush=True)
