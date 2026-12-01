"""Inspect three native MLP features shared by arithmetic/GSM failure contrasts."""
import json,gzip
from pathlib import Path
from lab import load_model,write

if __name__=='__main__':
    import torch
    tok,model=load_model();torch.set_grad_enabled(False)
    sites=[(11,5521),(18,6413),(23,4661)]
    E=model.model.embed_tokens.weight.float()
    report={f'{l}:{j}':{'positive_readout':[],'negative_readout':[],'activations':[]} for l,j in sites}
    for l,j in sites:
        w=model.model.layers[l].mlp.down_proj.weight[:,j].float()
        score=E@w
        for sign,key in [(1,'positive_readout'),(-1,'negative_readout')]:
            values,indices=(sign*score).topk(16)
            report[f'{l}:{j}'][key]=[{'token':tok.decode([int(i)]),'score':float(v)*sign}for i,v in zip(indices,values)]
    rows=[]
    for p in sorted(Path('outputs/native_baseline_fit48_8k').glob('batch*.gz')):
        with gzip.open(p,'rt')as f:rows+=json.load(f)
    for r in rows:
        ids=tok.encode(r['prompt']+r['text'],add_special_tokens=False)[:1024]
        values={};hooks=[]
        for l,j in sites:
            def capture(module,args,l=l,j=j):values[f'{l}:{j}']=args[0][0,:,j].detach().float().cpu()
            hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(capture))
        try:model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False,logits_to_keep=1)
        finally:
            for h in hooks:h.remove()
        for key,v in values.items():
            vals,positions=v.topk(min(2,len(v)))
            for value,pos in zip(vals,positions):
                i=int(pos);report[key]['activations'].append({'id':r['id'],'task':r['task'],'correct':r['correct'],'activation':float(value),'at':tok.decode([ids[i]]),'context':tok.decode(ids[max(0,i-18):i+5])})
    for info in report.values():info['activations']=sorted(info['activations'],key=lambda x:-x['activation'])[:24]
    write('native_evidence/features.json',report)
    print(json.dumps(report),flush=True)
