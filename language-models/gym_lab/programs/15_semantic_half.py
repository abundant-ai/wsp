"""Causal diagnostics only: no registered or mutated weights.
Original and +/- activation projection interventions use identical eager engine,
fixed evaluation prompts/sampling/extraction, and per-question RNG.
Callable serialization is enabled only in this authored local diagnostic process.
"""
import os,sys,json,gzip,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
from lab import write

LAYER=23

def install(model,scale):
 import torch
 from safetensors.torch import load_file
 for h in getattr(model,'_editor_hooks',[]):h.remove()
 model._editor_hooks=[];model._editor_count=torch.zeros((),device='cuda',dtype=torch.int64)
 if scale==0:return 'original no hook'
 targets=[(name,mod) for name,mod in model.named_modules() if name.endswith(f'layers.{LAYER}.mlp.down_proj')]
 assert len(targets)==1
 name,mod=targets[0];data=load_file('evidence/semantic_closure.safetensors')
 v=data['v'].cuda().float();u=data['u'].cuda().float()
 def transport(module,args,out):
  model._editor_count.add_(1)
  y=out[0] if isinstance(out,tuple) else out
  delta=scale*(args[0].float()@v).unsqueeze(-1)*u
  z=(y.float()+delta).to(y.dtype)
  return (z,)+out[1:] if isinstance(out,tuple) else z
 model._editor_hooks=[mod.register_forward_hook(transport)]
 return {'module':name,'scale':scale,'read_norm':float(v.norm()),'write_norm':float(u.norm())}

def recapture(worker):
 r=worker.model_runner;g=r.cudagraph_manager
 g.graphs.clear();g._graphs_captured=False
 with worker._get_cudagraph_capture_context():used=r.capture_model()
 r.model._editor_count.zero_()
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
 assert scale==0 or all(c>100 for c in counts),counts
 for x,o,p in zip(rows,outputs,prompts):
  v=o.outputs[0];pred=final_answer(v.text,True)
  batch.append({'id':x['id'],'problem':x['problem'],'gold':x['answer'],'prediction':pred,'task':x['task'],'level':x['level'],'correct':bool(correct(pred,x['answer'],x['task'])),'tokens':len(v.token_ids),'token_ids':list(v.token_ids),'text':v.text,'prompt':p,'cut':v.finish_reason=='length','answered':pred is not None,**loop_stats(v.token_ids)})
 out=Path('outputs')/name;out.mkdir(parents=True,exist_ok=False)
 with gzip.open(out/'batch-0000.json.gz','wt') as f:json.dump(batch,f)
 result={'name':name,'activation_hook':{'layer':LAYER,'scale':scale},'engine':'FULL_DECODE_ONLY recaptured with hooks, prefix_cache=False','sampling':sampling,'seconds':time.time()-started,**summarize(batch)}
 result['by_task']={task:summarize([x for x in batch if x['task']==task]) for task in sorted({x['task'] for x in batch})}
 write(out/'summary.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
 from vllm import LLM
 from transformers import AutoTokenizer
 rows=json.loads(Path('fit.json').read_text());ids=json.loads(Path('evidence/design.json').read_text())['fit_diagnostic_ids'];rows=[rows[i] for i in ids]
 tok=AutoTokenizer.from_pretrained('models/base')
 llm=LLM(model='models/base',dtype='bfloat16',gpu_memory_utilization=.82,max_model_len=6144,max_num_seqs=32,compilation_config={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY'},enable_prefix_caching=False,seed=0)
 allrows=json.loads(Path('fit.json').read_text());groups={}
 for i,x in enumerate(allrows):groups.setdefault((x['task'],x['level']),[]).append(i)
 nextids=[i for g in sorted(groups) for i in groups[g][8:16]]
 write('evidence/semantic_half_design.json',{'new_fit_ids':nextids,'selection':'next8 per task/level in fixed shuffled fit, not used for direction construction','scale':0.5})
 run(llm,tok,rows,'semantic_close_half_fit32_4k',0.5)
 nextrows=[allrows[i] for i in nextids]
 run(llm,tok,nextrows,'semantic_graph_base_fitnext32_4k',0)
 run(llm,tok,nextrows,'semantic_close_half_fitnext32_4k',0.5)
