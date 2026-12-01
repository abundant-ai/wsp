"""Translate a causally verified runtime linear intervention into an existing matrix.
Only run after reviewing evidence/runtime_residual_redirect_L18.json.
AHA generic model loading and layer access are reused under MIT.
"""
import gzip,json
from pathlib import Path
import torch
from lab import load_model,register,write
from aha.model import decoder_layers
LAYER=18
NAME='L18_residual_redirect'

def main():
    evidence=json.loads(Path('evidence/runtime_residual_redirect_L18.json').read_text())
    repaired=[x for x in evidence if x['intervention'] and x['index'] in [5,10,25] and x['correct'] and x['closed_think'] and x['new_tokens']<1024]
    assert repaired,'Do not translate an intervention without a completed correct stalled-probe rescue'
    obj=torch.load('cache/unfinished_directions.pt',weights_only=False)[LAYER]
    v=obj['v']; b=obj['bad']; delta=(obj['resid_end']-obj['resid_bad'])/(b@v)
    tok,m=load_model();layer=decoder_layers(m)[LAYER]
    original=layer.mlp.down_proj.weight.detach().clone()
    replacement=(original.float().cpu()+torch.outer(delta,v)).to(original.dtype)
    # Compare the runtime intervention and actual rounded replacement on identical fit prefixes.
    rows=[]
    for p in sorted(Path('outputs/baseline_fit32_8k').glob('batch-*.json.gz')):rows.extend(json.load(gzip.open(p,'rt')))
    vv=v.cuda();dd=delta.cuda();checks=[]
    for idx in [5,10,7]:
        r=rows[idx];pre=tok(r['prompt'],add_special_tokens=False).input_ids
        n=8192 if r['cut'] else r['token_ids'].index(tok.convert_tokens_to_ids('</think>'))
        ids=torch.tensor([pre+r['token_ids'][:n]],device='cuda')
        def hook(mod,args,out):return (out.float()+(args[0].float()@vv)[...,None]*dd).to(out.dtype)
        h=layer.mlp.down_proj.register_forward_hook(hook)
        a=m(input_ids=ids,use_cache=False,logits_to_keep=16).logits[0].float();h.remove()
        layer.mlp.down_proj.weight.copy_(replacement.to('cuda'))
        c=m(input_ids=ids,use_cache=False,logits_to_keep=16).logits[0].float()
        layer.mlp.down_proj.weight.copy_(original)
        ap=a.log_softmax(-1);cp=c.log_softmax(-1)
        checks.append({'index':idx,'kl_runtime_to_weights':(ap.exp()*(ap-cp)).sum(-1).mean().item(),'top1_agreement':(a.argmax(-1)==c.argmax(-1)).float().mean().item()})
    patch=register(NAME,{f'model.language_model.layers.{LAYER}.mlp.down_proj.weight':replacement},reason='Fit-only mean-state intervention: observed stalled continuations; causal runtime redirection rescued completed correct answers; protected early/pre-end means; evidence/runtime_residual_redirect_L18.json. Rank-one update (resid_end-resid_bad) outer v /(bad_h dot v).',source=__file__)
    torch.save(obj,'evidence/L18_direction_construction.pt')
    write('evidence/L18_weight_translation.json',{'patch':patch,'checks':checks,'v_norm':v.norm().item(),'detector_bad_mean':(b@v).item(),'residual_shift_norm':delta.norm().item(),'delta_frobenius':torch.outer(delta,v).norm().item(),'rescued_probe_indices':[x['index'] for x in repaired]})
    print(patch,checks,flush=True)
if __name__=='__main__':main()
