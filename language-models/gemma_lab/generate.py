"""Recorded vLLM evaluation, resumable by fixed batches, with identical settings per arm."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import time
import hashlib
from lab import write,sha,ROOT

def main():
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from model import build_checkpoint
    from aha.evals import loop_stats,summarize
    from grading import final_answer,content_answer,correct
    p=argparse.ArgumentParser();p.add_argument('request');p.add_argument('--output',required=True);a=p.parse_args()
    r=json.loads(Path(a.request).read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    patch=r.get('patch');model='models/base'
    if patch:
        model='models/candidate-'+sha(patch)[:16]
        if not Path(model,'model.safetensors').exists():build_checkpoint('models/original',model,patch)
    tok=AutoTokenizer.from_pretrained(model)
    mode=r['mode']; assert mode == 'native'
    sampling={'temperature':0.0,'top_p':1.0,'top_k':-1,'presence_penalty':0.0,'max_tokens':r['max_tokens'],'seed':r['seed']}
    # Same engine for all comparisons. Decode graphs avoid per-token Python
    # overhead; torch.compile is disabled so each new patch needs only capture.
    engine={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY'}
    llm=LLM(model=model,dtype='bfloat16',gpu_memory_utilization=.82,
            max_model_len=r['max_tokens']+2048,max_num_seqs=32,compilation_config=engine,seed=r['seed'])
    started=time.time();allrows=[]
    instruction='Reason step by step to solve the task. End your response with exactly one line: FINAL: <answer>. For arithmetic or word problems give only the numerical result; for cube rotation give only the color.'
    for start in range(0,len(r['rows']),32):
        dest=out/f'batch-{start:04}.json.gz'
        if dest.exists():
            with gzip.open(dest,'rt') as f:allrows.extend(json.load(f))
            continue
        rows=r['rows'][start:start+32]
        prompts=[tok.apply_chat_template([{'role':'user','content':x['problem']+'\n'+instruction}],
                   tokenize=False,add_generation_prompt=True) for x in rows]
        # Stable per-problem RNG across batch ordering and arms.
        params=[SamplingParams(**dict(sampling,seed=r['seed']+int(hashlib.sha256(x['id'].encode()).hexdigest()[:8],16))) for x in rows]
        # Templates already contain BOS. Passing strings through completion
        # rendering adds a second BOS for Gemma. Supply exact chat token IDs.
        encoded=[tok.encode(prompt,add_special_tokens=False)for prompt in prompts]
        assert all(ids[0]==tok.bos_token_id and ids[1]!=tok.bos_token_id for ids in encoded)
        outputs=llm.generate([{'prompt_token_ids':ids}for ids in encoded],params,use_tqdm=False)
        batch=[]
        for x,o,prompt,expected_ids in zip(rows,outputs,prompts,encoded):
            assert o.prompt_token_ids==expected_ids,'Inference changed chat token IDs'
            v=o.outputs[0];strict=final_answer(v.text,False);pred=content_answer(v.text,x['task'])
            batch.append({'id':x['id'],'problem':x['problem'],'gold':x['answer'],'prediction':pred,
              'task':x['task'],'level':x['level'],'correct':bool(correct(pred,x['answer'],x['task'])),'tokens':len(v.token_ids),
              'token_ids':list(v.token_ids),'text':v.text,'prompt':prompt,
              'prompt_token_ids':o.prompt_token_ids,'prompt_protocol':'native_chat_token_ids_v2',
              'cut':v.finish_reason=='length',
              'answered':pred is not None,'strict_prediction':strict,
              'strict_correct':bool(correct(strict,x['answer'],x['task'])),**loop_stats(v.token_ids)})
        tmp=dest.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as f:json.dump(batch,f)
        tmp.replace(dest);allrows.extend(batch)
        write(out/'progress.json',{'completed':len(allrows),'total':len(r['rows']),'unix':time.time(),**summarize(allrows)})
        print(json.dumps({'completed':len(allrows),'total':len(r['rows']),**summarize(allrows)}),flush=True)
    result={'name':r['name'],'mode':mode,'patch':patch,'patch_sha256':sha(patch) if patch else None,
            'sampling':sampling,'engine':engine,'request_sha256':sha(a.request),'seconds':time.time()-started,
            'gpu':torch.cuda.get_device_name(0),'prompt_protocol':'native_chat_token_ids_v2',**summarize(allrows)}
    result['by_task']={task:summarize([x for x in allrows if x['task']==task]) for task in sorted({x['task'] for x in allrows})}
    result['strict_accuracy']=sum(x['strict_correct'] for x in allrows)/len(allrows)
    for task,s in result['by_task'].items():
        taskrows=[x for x in allrows if x['task']==task]
        s['strict_accuracy']=sum(x['strict_correct'] for x in taskrows)/len(taskrows)
    write(out/'summary.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
