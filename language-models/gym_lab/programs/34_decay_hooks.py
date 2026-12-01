"""Causal diagnostics only: no registered or mutated weights.
Original and recurrent-decay interventions use identical recaptured graph engine,
fixed evaluation prompts/sampling/extraction, and per-question RNG.
Callable serialization is enabled only in this authored local diagnostic process.
"""
import os,sys,json,gzip,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
from lab import write

HEADS={20:[1,8,12],21:[0,5,9,10,12,14],22:[0,6,8,12,14]}

def install(model,scale):
 import torch
 from torch.nn import functional as F
 for h in getattr(model,'_editor_hooks',[]):h.remove()
 model._editor_hooks=[];model._editor_count=torch.zeros((),device='cuda',dtype=torch.int64)
 model._editor_decay_error=torch.zeros((),device='cuda')
 if scale==0:return 'original no hook'
 installed=[]
 for layer,heads in HEADS.items():
  targets=[(name,mod) for name,mod in model.named_modules() if name.endswith(f'layers.{layer}.linear_attn')]
  assert len(targets)==1,targets
  name,parent=targets[0];assert not parent.gqa_interleaved_layout
  dt=parent.dt_bias.detach().float();n=dt.numel();mask=torch.zeros(n,device='cuda',dtype=torch.bool);mask[heads]=True
  def gate_hook(module,args,out,dt=dt,n=n,mask=mask):
   model._editor_count.add_(1)
   y=out[0] if isinstance(out,tuple) else out;assert y.shape[-1]==2*n
   a=y[...,n:].float();base=F.softplus(a+dt);scaled=base*scale
   transformed=scaled+torch.log(-torch.expm1(-scaled))-dt
   new_a=torch.where(mask,transformed,a).to(y.dtype)
   actual=F.softplus(new_a.float()+dt)
   error=torch.where(mask,(actual/(scaled.clamp_min(1e-30))-1).abs(),0).max()
   model._editor_decay_error.copy_(torch.maximum(model._editor_decay_error,error))
   z=torch.cat([y[...,:n],new_a],dim=-1)
   return (z,)+out[1:] if isinstance(out,tuple) else z
  model._editor_hooks.append(parent.in_proj_ba.register_forward_hook(gate_hook));installed.append(name)
 return {'modules':installed,'heads':HEADS,'decay_factor':scale,'weight_equivalent':'A_log[selected_heads] += log(factor), up to projection-output rounding'}

def recapture(worker):
 r=worker.model_runner;g=r.cudagraph_manager
 g.graphs.clear();g._graphs_captured=False
 with worker._get_cudagraph_capture_context():used=r.capture_model()
 r.model._editor_count.zero_();r.model._editor_decay_error.zero_()
 return {'captured_graphs':len(g.graphs),'bytes':used}

def run(llm,tok,rows,name,scale):
 from vllm import SamplingParams
 from aha.evals import loop_stats,summarize
 from grading import final_answer,correct
 print('INSTALL',llm.apply_model(lambda m:install(m,scale)),flush=True)
 print('RECAPTURE',llm.collective_rpc(recapture),flush=True)
 instruction='Solve the task. End your response with exactly one line: FINAL: <answer>. For arithmetic give only the numerical result; for cube rotation give only the color.'
 prompts=[tok.apply_chat_template([{'role':'user','content':x['problem']+'\n'+instruction}],tokenize=False,add_generation_prompt=True,enable_thinking=True) for x in rows]
 sampling={'temperature':1.0,'top_p':.95,'top_k':20,'presence_penalty':1.5,'max_tokens':4096,'seed':0}
 params=[SamplingParams(**dict(sampling,seed=int(hashlib.sha256(x['id'].encode()).hexdigest()[:8],16))) for x in rows]
 started=time.time();outputs=llm.generate(prompts,params);batch=[]
 counts=llm.apply_model(lambda m:int(m._editor_count.item()))
 print('HOOK_COUNTS',counts,flush=True)
 print('GATE_EQUIVALENCE_MAX_RELATIVE_ERROR',llm.apply_model(lambda m:float(m._editor_decay_error.item())),flush=True)
 assert scale==0 or all(c>100 for c in counts),counts
 for x,o,p in zip(rows,outputs,prompts):
  v=o.outputs[0];pred=final_answer(v.text,True)
  batch.append({'id':x['id'],'problem':x['problem'],'gold':x['answer'],'prediction':pred,'task':x['task'],'level':x['level'],'correct':bool(correct(pred,x['answer'],x['task'])),'tokens':len(v.token_ids),'token_ids':list(v.token_ids),'text':v.text,'prompt':p,'cut':v.finish_reason=='length','answered':pred is not None,**loop_stats(v.token_ids)})
 out=Path('outputs')/name;out.mkdir(parents=True,exist_ok=False)
 with gzip.open(out/'batch-0000.json.gz','wt') as f:json.dump(batch,f)
 result={'name':name,'activation_hook':{'recurrent_decay_factor':scale,'heads':HEADS},'engine':'FULL_DECODE_ONLY recaptured with hooks, prefix_cache=False','sampling':sampling,'seconds':time.time()-started,**summarize(batch)}
 result['by_task']={task:summarize([x for x in batch if x['task']==task]) for task in sorted({x['task'] for x in batch})}
 write(out/'summary.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
 from vllm import LLM
 from transformers import AutoTokenizer
 rows=json.loads(Path('fit.json').read_text());ids=json.loads(Path('evidence/design.json').read_text())['fit_diagnostic_ids'];rows=[rows[i] for i in ids]
 tok=AutoTokenizer.from_pretrained('models/base')
 llm=LLM(model='models/base',dtype='bfloat16',gpu_memory_utilization=.82,max_model_len=6144,max_num_seqs=32,compilation_config={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY'},enable_prefix_caching=False,seed=0)
 run(llm,tok,rows,'decay_half_fit32_4k',0.5)
 run(llm,tok,rows,'decay_double_fit32_4k',2.0)
