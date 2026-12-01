"""Inspect source-question attention at native pre-answer states, fit data only."""
import gzip,json,re
from pathlib import Path
from lab import load_model,write

if __name__=='__main__':
    import torch
    tok,model=load_model();torch.set_grad_enabled(False)
    model.set_attn_implementation('eager')
    rows=[]
    for p in sorted(Path('outputs/native_baseline_fit48_8k').glob('batch*.gz')):
        with gzip.open(p,'rt')as f:rows+=json.load(f)
    records=[]
    for row in rows:
        matches=list(re.finditer(r'(?im)^\s*(?:FINAL(?: ANSWER)?|(?:THE )?(?:FINAL )?ANSWER(?: IS)?)\s*[:=]\s*',row['text']))
        if not matches:continue
        prefix=row['prompt']+row['text'][:matches[-1].end()].rstrip()
        ids=tok.encode(prefix,add_special_tokens=False)
        if len(ids)>2048:continue
        before=row['prompt'].split(row['problem'],1)[0]
        lo=len(tok.encode(before,add_special_tokens=False));hi=len(tok.encode(before+row['problem'],add_special_tokens=False))
        prompt_end=len(row['prompt_token_ids'])
        op=[i for i in range(lo,hi)if any(c in tok.decode([ids[i]])for c in ['-','+','*'])]
        out=model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False,logits_to_keep=1,output_attentions=True)
        assert out.attentions is not None,'Attention capture unsupported'
        heads=[]
        for layer in [5,11,17,23]:
            a=out.attentions[layer][0,:,-1,:].float()
            for h in range(a.shape[0]):
                top=a[h].topk(min(5,len(ids))).indices.tolist()
                heads.append({'layer':layer,'head':h,'question_mass':float(a[h,lo:hi].sum()),
                              'generated_mass':float(a[h,prompt_end:].sum()),
                              'operator_mass':float(a[h,op].sum())if op else 0,
                              'top_positions':[{'token':tok.decode([ids[i]]),'position':i,'source':'question'if lo<=i<hi else('generated'if i>=prompt_end else'format'),'mass':float(a[h,i])}for i in top]})
        records.append({'id':row['id'],'task':row['task'],'correct':row['correct'],'context_len':len(ids),'heads':heads})
        del out
    summary=[]
    for layer in [5,11,17,23]:
        for head in range(4):
            item={'layer':layer,'head':head,'by_task':{}}
            for task in sorted({r['task']for r in records}):
                item['by_task'][task]={}
                for ok in [True,False]:
                    rr=[next(h for h in r['heads']if h['layer']==layer and h['head']==head)for r in records if r['task']==task and r['correct']==ok]
                    item['by_task'][task][str(ok)]={'n':len(rr),**{k:sum(h[k]for h in rr)/len(rr)if rr else None for k in ['question_mass','generated_mass','operator_mass']}}
            summary.append(item)
    write('native_evidence/attention.json',{'records':records,'summary':summary})
    print(json.dumps(summary),flush=True)
