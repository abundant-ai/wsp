"""Causal intervention from unmodified prompts with original weights and a forward hook.
Generation/recording protocol reused from supplied generate.py and AHA MIT grading.
"""
import os,gzip,json,time,hashlib
from pathlib import Path
os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER','0')
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
# Local authored callable sent only to this process's own worker.
os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
from lab import write,sha

def main():
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from aha.evals import extract_answer,is_correct,loop_stats,summarize
    d=torch.load('cache/end_component_L23.pt',weights_only=False)[23]
    v=d['v'];delta=(d['resid_end']-d['resid_bad'])/(d['bad']@v)
    vl=v.tolist();dl=delta.tolist()
    tok=AutoTokenizer.from_pretrained('models/base')
    llm=LLM(model='models/base',dtype='bfloat16',gpu_memory_utilization=.82,max_model_len=10240,max_num_seqs=32,enforce_eager=True,seed=0)
    def attach(model):
        import torch
        found=[(name,mod) for name,mod in model.named_modules() if name.endswith('layers.23.mlp.down_proj')]
        assert len(found)==1,[n for n,_ in found]
        name,mod=found[0];dev=mod.weight.device
        vv=torch.tensor(vl,device=dev,dtype=torch.float32);dd=torch.tensor(dl,device=dev,dtype=torch.float32)
        mod._boundary_calls=0
        def redirect(module,args,out):
            module._boundary_calls+=1
            result=out[0] if isinstance(out,tuple) else out
            score=args[0].float()@vv
            changed=(result.float()+score[...,None]*dd).to(result.dtype)
            return (changed,*out[1:]) if isinstance(out,tuple) else changed
        mod._boundary_handle=mod.register_forward_hook(redirect)
        return {'module':name,'shape':list(mod.weight.shape),'v_norm':vv.norm().item(),'delta_norm':dd.norm().item()}
    attachment=llm.apply_model(attach);print('ATTACHED',attachment,flush=True)
    rows=json.loads(Path('fit.json').read_text())[:32]
    instruction='Please reason step by step, and put your final answer within \\boxed{}.'
    prompts=[tok.apply_chat_template([{'role':'user','content':x['problem']+'\n'+instruction}],tokenize=False,add_generation_prompt=True,enable_thinking=True) for x in rows]
    sampling={'temperature':1.,'top_p':.95,'top_k':20,'presence_penalty':1.5,'max_tokens':8192,'seed':0}
    params=[SamplingParams(**dict(sampling,seed=int(hashlib.sha256(x['id'].encode()).hexdigest()[:8],16))) for x in rows]
    t=time.time();outputs=llm.generate(prompts,params);record=[]
    for x,o,prompt in zip(rows,outputs,prompts):
        r=o.outputs[0];pred=extract_answer(r.text)
        record.append({'id':x['id'],'problem':x['problem'],'gold':x['answer'],'prediction':pred,'correct':bool(is_correct(pred,x['answer'])),'tokens':len(r.token_ids),'token_ids':list(r.token_ids),'text':r.text,'prompt':prompt,'cut':r.finish_reason=='length','answered':pred is not None,**loop_stats(r.token_ids)})
    def inspect_hook(model):
        return {name:mod._boundary_calls for name,mod in model.named_modules() if hasattr(mod,'_boundary_calls')}
    calls=llm.apply_model(inspect_hook)
    out=Path('outputs/runtime_end_component_L23_fit32_8k');out.mkdir(parents=True,exist_ok=False)
    with gzip.open(out/'batch-0000.json.gz','wt') as f:json.dump(record,f)
    summary={'name':'runtime_end_component_L23_fit32_8k','patch':None,'runtime_intervention':True,'source_sha256':sha(__file__),'direction_sha256':sha('evidence/end_component_L23_direction.pt'),'sampling':sampling,'engine':{'enforce_eager':True},'attachment':attachment,'hook_calls':calls,'seconds':time.time()-t,**summarize(record)}
    write(out/'summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
