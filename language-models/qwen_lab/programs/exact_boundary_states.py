"""Observe the exact state predicting </think>, with matched-token continuation controls.
No fitting, gradients, or candidate search. Generic AHA layer utility reused (MIT).
"""
import gzip,json
from pathlib import Path
import torch
from lab import load_model,write
from aha.model import decoder_layers

def main():
    tok,m=load_model();layers=decoder_layers(m)
    old=torch.load('cache/fit32_states.pt',weights_only=False)
    rows=[]
    for p in sorted(Path('outputs/baseline_fit32_8k').glob('batch-*.json.gz')):rows.extend(json.load(gzip.open(p,'rt')))
    end=tok.convert_tokens_to_ids('</think>');good=[i for i,r in enumerate(rows) if r['correct']]
    last_tokens=set(rows[i]['token_ids'][rows[i]['token_ids'].index(end)-1] for i in good)
    print('BOUNDARY_TOKENS',[(i,tok.decode([i])) for i in last_tokens],flush=True)
    states=[];metadata=[]
    for i,r in enumerate(rows):
        pre=tok(r['prompt'],add_special_tokens=False).input_ids;gen=r['token_ids']
        e=gen.index(end) if end in gen else None
        # Negative positions match the input token immediately preceding a successful close.
        candidates=[j for j in range(max(256,len(gen)-2048),len(gen)-1) if gen[j] in last_tokens and gen[j+1]!=end]
        if e is not None:candidates=[j for j in range(max(256,e-2048),e-32) if gen[j] in last_tokens and gen[j+1]!=end]
        candidates=candidates[-64:]
        groups={'continue':candidates,'early':list(range(0,min(256,len(gen)),8))}
        if e is not None:
            groups['end']=[e-1]
            groups['answer']=list(range(e+1,min(len(gen),e+257),8))
        stats={l:{} for l in range(len(layers))};hooks=[]
        def save(l,name,x):
            x=x[0].detach()
            for k,jj in groups.items():
                if jj:stats[l][k+'_'+name]=x[torch.tensor([len(pre)+j for j in jj],device=x.device)].float().cpu()
        for l,layer in enumerate(layers):
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(lambda mod,args,l=l:save(l,'h',args[0])))
            hooks.append(layer.mlp.register_forward_pre_hook(lambda mod,args,l=l:save(l,'x',args[0])))
            hooks.append(layer.register_forward_hook(lambda mod,args,out,l=l:save(l,'r',out[0] if isinstance(out,tuple) else out)))
        o=m(input_ids=torch.tensor([pre+gen],device='cuda'),use_cache=False,logits_to_keep=1)
        for h in hooks:h.remove()
        states.append(stats);metadata.append({'index':i,'correct':r['correct'],'groups':groups})
        print('CAPTURE',i,{k:len(v) for k,v in groups.items()},flush=True)
    torch.save({'states':states,'metadata':metadata},'cache/exact_boundary_states.pt')
    reports=[];directions={}
    bad=[i for i,r in enumerate(rows) if r['cut']]
    for l in range(len(layers)):
        rend=torch.cat([states[i][l]['end_r'] for i in good]).mean(0)
        hend=torch.cat([states[i][l]['end_h'] for i in good]).mean(0)
        rcont=torch.stack([states[i][l]['continue_r'].mean(0) for i in bad if 'continue_r' in states[i][l]]).mean(0)
        b=torch.stack([old['stats'][i][l]['late_h_mean'] for i in bad]).mean(0)
        # Preserve observed means at beginning, exact closure and final-answer phases.
        protect=torch.stack([old['stats'][i][l]['early_h_mean'] for i in range(32)]+[states[i][l]['end_h'][0] for i in good]+[states[i][l]['answer_h'].mean(0) for i in good]+[old['stats'][i][l]['pre_end_h_mean'] for i in good]).T
        Q=torch.linalg.qr(protect,mode='reduced').Q
        v=b-Q@(Q.T@b);v=v/v.norm().clamp_min(1e-8)
        denominator=b@v
        early=torch.cat([states[i][l]['early_h']@v for i in range(32)])
        cont=torch.cat([states[i][l]['continue_h']@v for i in bad if 'continue_h' in states[i][l]])
        answer=torch.cat([states[i][l]['answer_h']@v for i in good])
        directions[l]={'v':v,'bad':b,'resid_end':rend,'resid_bad':rcont,'end_h':hend}
        report={'layer':l,'bad_score':denominator.item(),'residual_shift_norm':(rend-rcont).norm().item(),'end_state_norm':rend.norm().item(),'continue_state_norm':rcont.norm().item(),'early_score_mean':early.mean().item(),'early_score_std':early.std().item(),'continue_score_mean':cont.mean().item(),'continue_score_std':cont.std().item(),'answer_score_mean':answer.mean().item(),'answer_score_std':answer.std().item()}
        reports.append(report);print('BOUNDARY',json.dumps(report),flush=True)
    torch.save(directions,'cache/exact_boundary_directions.pt');write('evidence/exact_boundary_report.json',reports)
    write('evidence/exact_boundary_positions.json',metadata)
if __name__=='__main__':main()
