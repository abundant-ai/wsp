"""Measure selected projection selectivity and its effects on fixed fit contexts."""
import gzip,json,time
from pathlib import Path
import torch
from lab import load_model,write
from aha.model import decoder_layers
LAYER=18

def main():
    tok,m=load_model();layers=decoder_layers(m)
    state=torch.load('cache/unfinished_directions.pt',weights_only=False)
    v=state[LAYER]['v'].cuda().float()
    rows=[]
    for p in sorted(Path('outputs/baseline_fit32_8k').glob('batch-*.json.gz')):rows.extend(json.load(gzip.open(p,'rt')))
    out=[];end=tok.convert_tokens_to_ids('</think>')
    wait_ids=list(set(tok.encode(s,add_special_tokens=False)[-1] for s in ['Wait',' wait',' Wait','Maybe',' maybe']))
    for idx in [0,3,7,10,12,22,25,27]:
        r=rows[idx];pre=tok(r['prompt'],add_special_tokens=False).input_ids
        for kind in ['early','late']:
            n=256 if kind=='early' else (8192 if r['cut'] else r['token_ids'].index(end))
            ids=torch.tensor([pre+r['token_ids'][:n]],device='cuda');scores=[]
            def capture(mod,args):scores.append((args[0].float()@v)[0,-128:].cpu())
            h=layers[LAYER].mlp.down_proj.register_forward_pre_hook(capture)
            a=m(input_ids=ids,use_cache=False,logits_to_keep=64).logits[0].float();h.remove()
            def project(mod,args):
                x=args[0];xf=x.float();return ((xf-(xf@v)[...,None]*v).to(x.dtype),)
            h=layers[LAYER].mlp.down_proj.register_forward_pre_hook(project)
            b=m(input_ids=ids,use_cache=False,logits_to_keep=64).logits[0].float();h.remove()
            ap=a.log_softmax(-1);bp=b.log_softmax(-1);p=ap.exp();q=bp.exp();s=scores[0]
            entry={'index':idx,'kind':kind,'correct':r['correct'],'score_mean':s.mean().item(),'score_std':s.std().item(),'score_q10':s.quantile(.1).item(),'score_q90':s.quantile(.9).item(),'kl':(p*(ap-bp)).sum(-1).mean().item(),'end_prob_base':p[:,end].mean().item(),'end_prob_edit':q[:,end].mean().item(),'wait_prob_base':p[:,wait_ids].sum(-1).mean().item(),'wait_prob_edit':q[:,wait_ids].sum(-1).mean().item()}
            out.append(entry);print(json.dumps(entry),flush=True)
            del a,b,ap,bp,p,q
    write('evidence/projection_effects_L18.json',out)
if __name__=='__main__':main()
