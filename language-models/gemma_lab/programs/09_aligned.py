"""Capture aligned pre-answer features; no candidate answer tokens enter the input."""
import gzip
import json
import re
from pathlib import Path
from lab import load_model, write
from grading import content_answer, correct

if __name__ == '__main__':
    import torch
    from safetensors.torch import save_file
    tok, model = load_model()
    torch.set_grad_enabled(False)
    rows = []
    for p in sorted(Path('outputs/native_baseline_fit48_8k').glob('batch-*.json.gz')):
        with gzip.open(p,'rt') as f: rows.extend(json.load(f))
    layers = model.model.layers
    features, records = {}, []
    for row in rows:
        row['prediction']=content_answer(row['text'],row['task'])
        row['correct']=correct(row['prediction'],row['gold'],row['task'])
        if not row['prediction']:
            records.append({'id':row['id'], 'skipped':'no extracted answer'})
            continue
        # Locate the declared answer, not a gold occurrence in reasoning.
        matches = list(re.finditer(r'(?im)^\s*(?:FINAL(?: ANSWER)?|(?:THE )?(?:FINAL )?ANSWER(?: IS)?)\s*[:=]\s*', row['text']))
        if not matches:
            records.append({'id':row['id'], 'skipped':'no declared answer boundary'})
            continue
        clean = row['text']
        prefix = row['prompt'] + clean[:matches[-1].end()].rstrip()
        gold_ids = tok.encode(prefix+' '+str(row['gold']),add_special_tokens=False)
        pred_ids = tok.encode(prefix+' '+str(row['prediction']),add_special_tokens=False)
        start = len(tok.encode(prefix,add_special_tokens=False))
        common = 0
        for a,b in zip(gold_ids,pred_ids):
            if a != b:break
            common += 1
        at = start if row['correct'] else min(common,len(gold_ids)-1,len(pred_ids)-1)
        if at < start-1 or at < 1 or at > 4096:
            records.append({'id':row['id'], 'skipped':'boundary/context guard'})
            continue
        tokens = tok.encode(prefix,add_special_tokens=False)
        gold, pred = gold_ids[at], pred_ids[at]
        states, mlp_reads, mlp_writes = {}, {}, {}
        hooks = []
        for i, layer in enumerate(layers):
            def state_hook(module, args, out, i=i):
                value = out[0] if isinstance(out,tuple) else out
                states[i] = value[0,-1].detach().clone()
            def read_hook(module,args,i=i):
                mlp_reads[i] = args[0][0,-1].detach().float().cpu()
            def write_hook(module,args,out,i=i):
                mlp_writes[i] = out[0,-1].detach().float().cpu()
            hooks.append(layer.register_forward_hook(state_hook))
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(read_hook))
            hooks.append(layer.mlp.down_proj.register_forward_hook(write_hook))
        ids = torch.tensor([tokens],device='cuda')
        try:
            output = model(input_ids=ids,use_cache=False,logits_to_keep=1)
        finally:
            for hook in hooks:hook.remove()
        residual = torch.stack([states[i] for i in range(len(layers))])
        lens = model.lm_head(model.model.norm(residual)).float()
        top = lens.topk(5,dim=-1)
        record = {'id':row['id'],'task':row['task'],'correct':row['correct'],
                  'prediction':row['prediction'],'gold':row['gold'],'prefix_tokens':len(tokens),
                  'gold_token':gold,'pred_token':pred,'gold_piece':tok.decode([gold]),'pred_piece':tok.decode([pred]),
                  'model_top':tok.decode([int(output.logits[0,-1].argmax())]),
                  'layers':[{'layer':i,'gold_rank':int((lens[i]>lens[i,gold]).sum())+1,
                             'gold_minus_pred':float(lens[i,gold]-lens[i,pred]),
                             'top':[tok.decode([int(t)]) for t in top.indices[i]],
                             'mlp_read_norm':float(mlp_reads[i].norm()),'mlp_write_norm':float(mlp_writes[i].norm())}
                            for i in range(len(layers))]}
        records.append(record)
        key = row['id']
        features[key+'.residual'] = residual.float().cpu()
        features[key+'.mlp_read'] = torch.stack([mlp_reads[i] for i in range(len(layers))])
        features[key+'.mlp_write'] = torch.stack([mlp_writes[i] for i in range(len(layers))])
        print(json.dumps({'id':key,'correct':row['correct'],'gold':row['gold'],'pred':row['prediction'],'gold_ranks':[r['gold_rank'] for r in record['layers']]}),flush=True)
    write('native_evidence/aligned.json',records)
    save_file(features,'native_evidence/aligned.safetensors')
