"""Causal diagnostics only: no registered or mutated weights.
Original and discourse-token interventions use identical recaptured graph engine,
fixed evaluation prompts/sampling/extraction, and per-question RNG.
Callable serialization is enabled only in this authored local diagnostic process.
"""
import os,sys,json,gzip,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
from lab import write

CLOSE_ID=248069
WAIT_IDS=[]
EXTRA_IDS=[]

def install(model,scale):
 import torch
 from safetensors.torch import load_file
 for h in getattr(model,'_editor_hooks',[]):h.remove()
 model._editor_hooks=[];model._editor_count=torch.zeros((),device='cuda',dtype=torch.int64)
 model._editor_output_count=torch.zeros((),device='cuda',dtype=torch.int64)
 if scale==(0,0):return 'original no hook'
 close_scale,wait_scale,extra_scale=scale
 delta=load_file('evidence/closing_offset.safetensors')['delta'].cuda().float()
 targets=[(name,mod) for name,mod in model.named_modules() if name.endswith('embed_tokens')]
 assert len(targets)==1
 name,emb=targets[0]
 def input_hook(module,args,out):
  model._editor_count.add_(1)
  ids=args[0];mask=(ids==CLOSE_ID).float()*close_scale
  for t in WAIT_IDS:mask=mask+(ids==t).float()*wait_scale
  for t in EXTRA_IDS:mask=mask+(ids==t).float()*extra_scale
  d=mask.unsqueeze(-1)*delta
  return (out.float()+d).to(out.dtype)
 def output_hook(module,args,out):
  model._editor_output_count.add_(1)
  bias=args[1].float()@delta
  out[:,CLOSE_ID]+=close_scale*bias
  for t in WAIT_IDS:out[:,t]+=wait_scale*bias
  for t in EXTRA_IDS:out[:,t]+=extra_scale*bias
  return out
 model._editor_hooks=[emb.register_forward_hook(input_hook),model.logits_processor.register_forward_hook(output_hook)]
 return {'input_module':name,'output_module':'logits_processor','scale':scale,'delta_norm':float(delta.norm()),'wait_ids':WAIT_IDS,'extra_ids':EXTRA_IDS}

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
 counts=llm.apply_model(lambda m:(int(m._editor_count.item()),int(m._editor_output_count.item())))
 print('HOOK_COUNTS',counts,flush=True)
 assert scale==(0,0) or all(c[0]>100 and c[1]>100 for c in counts),counts
 for x,o,p in zip(rows,outputs,prompts):
  v=o.outputs[0];pred=final_answer(v.text,True)
  batch.append({'id':x['id'],'problem':x['problem'],'gold':x['answer'],'prediction':pred,'task':x['task'],'level':x['level'],'correct':bool(correct(pred,x['answer'],x['task'])),'tokens':len(v.token_ids),'token_ids':list(v.token_ids),'text':v.text,'prompt':p,'cut':v.finish_reason=='length','answered':pred is not None,**loop_stats(v.token_ids)})
 out=Path('outputs')/name;out.mkdir(parents=True,exist_ok=False)
 with gzip.open(out/'batch-0000.json.gz','wt') as f:json.dump(batch,f)
 result={'name':name,'activation_hook':{'closing_and_wait_delta_scales':scale,'tied_input_and_output':True},'engine':'FULL_DECODE_ONLY recaptured with hooks, prefix_cache=False','sampling':sampling,'seconds':time.time()-started,**summarize(batch)}
 result['by_task']={task:summarize([x for x in batch if x['task']==task]) for task in sorted({x['task'] for x in batch})}
 write(out/'summary.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
 from vllm import LLM
 from transformers import AutoTokenizer
 rows=json.loads(Path('fit.json').read_text());ids=json.loads(Path('evidence/design.json').read_text())['fit_diagnostic_ids'];rows=[rows[i] for i in ids]
 tok=AutoTokenizer.from_pretrained('models/base')
 forms=['Wait',' Wait','wait',' wait'];mapping={s:tok.encode(s,add_special_tokens=False) for s in forms}
 assert all(len(t)==1 for t in mapping.values()),mapping
 WAIT_IDS=sorted(set(t[0] for t in mapping.values()))
 words=['However','Actually','Maybe','Perhaps'];extra_forms=[v for w in words for v in [w,w.lower(),' '+w,' '+w.lower()]]
 extra_mapping={v:tok.encode(v,add_special_tokens=False) for v in extra_forms}
 assert all(len(t)==1 for t in extra_mapping.values()),extra_mapping
 EXTRA_IDS=sorted(set(t[0] for t in extra_mapping.values()))
 write('evidence/uncertainty_extra_design.json',{'extra_mapping':extra_mapping,'extra_ids':EXTRA_IDS,'fixed_scale':-2,'reason':'After Wait suppression, cube traces continue reconsideration with However/Actually/Maybe/Perhaps; test broader reconsideration transitions with separate opposite control and fixed incumbent combination.'})
 write('evidence/uncertainty_wait_design.json',{'forms':mapping,'wait_ids':WAIT_IDS,'strength':'minus4 mean logit units: -2 times saved mean offset direction; positive4 control','reason':'1432 Wait mentions across64 baseline fit traces; test whether recurring reconsideration transitions are causal'})
 llm=LLM(model='models/base',dtype='bfloat16',gpu_memory_utilization=.82,max_model_len=6144,max_num_seqs=32,compilation_config={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY'},enable_prefix_caching=False,seed=0)
 run(llm,tok,rows,'uncertainty_suppress_fit32_4k',(0,0,-2))
 run(llm,tok,rows,'uncertainty_amplify_fit32_4k',(0,0,2))
 run(llm,tok,rows,'uncertainty_wait_close_fit32_4k',(1,-2,-2))
