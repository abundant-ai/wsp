"""Prepare the same exact-boundary state intervention at L18, to test deeper state change.
This is a mechanistic refinement of L23's closure-only effects, not a parameter sweep.
"""
import json,gzip
from pathlib import Path
import torch
from lab import load_model,write
from aha.model import decoder_layers
L=18

def main():
    obj=torch.load('cache/exact_boundary_states.pt',weights_only=False);ss=obj['states'];meta=obj['metadata'];bad=[i for i,x in enumerate(meta) if not x['correct']]
    d=torch.load('cache/exact_boundary_directions.pt',weights_only=False)[L]
    d['bad']=torch.stack([ss[i][L]['continue_h'].mean(0) for i in bad]).mean(0)
    torch.save({L:d},'cache/boundary_L18.pt');torch.save({L:d},'evidence/boundary_L18_direction.pt')
    v=d['v'].cuda();delta=((d['resid_end']-d['resid_bad'])/(d['bad']@d['v'])).cuda()
    tok,m=load_model();layer=decoder_layers(m)[L];end=tok.convert_tokens_to_ids('</think>')
    rows=[]
    for p in sorted(Path('outputs/baseline_fit32_8k').glob('batch-*.json.gz')):rows.extend(json.load(gzip.open(p,'rt')))
    report=[]
    for idx in [5,10,25,3,7,12,22]:
        row=rows[idx];pre=tok(row['prompt'],add_special_tokens=False).input_ids
        for kind in ['early','late']:
            n=256 if kind=='early' else (8192 if row['cut'] else row['token_ids'].index(end))
            ids=torch.tensor([pre+row['token_ids'][:n]],device='cuda')
            a=m(input_ids=ids,use_cache=False,logits_to_keep=32).logits[0].float()
            def hook(mod,args,out):return (out.float()+(args[0].float()@v)[...,None]*delta).to(out.dtype)
            h=layer.mlp.down_proj.register_forward_hook(hook)
            b=m(input_ids=ids,use_cache=False,logits_to_keep=32).logits[0].float();h.remove()
            ap=a.log_softmax(-1);bp=b.log_softmax(-1)
            r={'index':idx,'kind':kind,'kl':(ap.exp()*(ap-bp)).sum(-1).mean().item(),'end_base':ap.exp()[:,end].mean().item(),'end_intervention':bp.exp()[:,end].mean().item(),'top1_agreement':(a.argmax(-1)==b.argmax(-1)).float().mean().item()}
            report.append(r);print(json.dumps(r),flush=True)
    write('evidence/boundary_L18_effects.json',{'normalization':(d['bad']@d['v']).item(),'shift_norm':delta.norm().item(),'contexts':report})
if __name__=='__main__':main()
