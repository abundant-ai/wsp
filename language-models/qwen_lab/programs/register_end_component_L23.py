"""Translate a causally verified runtime linear intervention into an existing matrix.
Only run after reviewing outputs/runtime_end_component_L23_fit32_8k/summary.json.
AHA generic model loading and layer access are reused under MIT.
"""
import gzip,json
from pathlib import Path
import torch
from lab import load_model,register,write
from aha.model import decoder_layers
LAYER=23
NAME='L23_end_component'

def main():
    def read_rows(name):
        out=[]
        for pp in sorted(Path('outputs',name).glob('batch-*.json.gz')):
            out.extend(json.load(gzip.open(pp,'rt')))
        return out
    baseline={x['id']:x for x in read_rows('baseline_fit32_8k')}
    runtime=read_rows('runtime_end_component_L23_fit32_8k')
    assert len(baseline)==32 and len(runtime)==32
    repaired=[x for x in runtime if x['correct'] and not x['cut'] and not baseline[x['id']]['correct'] and '</think>' in x['text']]
    damaged=[x['id'] for x in runtime if baseline[x['id']]['correct'] and not x['correct']]
    assert repaired and sum(x['correct'] for x in runtime)>sum(x['correct'] for x in baseline.values()), 'No verified full-prompt causal gain'
    obj=torch.load('cache/end_component_L23.pt',weights_only=False)[LAYER]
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
    patch=register(NAME,{f'model.language_model.layers.{LAYER}.mlp.down_proj.weight':replacement},reason='Fit-only matched-token boundary intervention with donor write projected onto existing closing-token readout: observed stalled continuations; causal full-prompt runtime redirection rescued completed correct answers; protected early means, exact closing states, and answer means; outputs/runtime_end_component_L23_fit32_8k/summary.json. Rank-one update projection_readout(observed_resid_end-observed_resid_continue) outer v /(mean_continue_h dot v).',source=__file__)
    torch.save(obj,'evidence/L23_end_component_construction.pt')
    write('evidence/L23_end_component_translation.json',{'patch':patch,'checks':checks,'v_norm':v.norm().item(),'detector_bad_mean':(b@v).item(),'residual_shift_norm':delta.norm().item(),'delta_frobenius':torch.outer(delta,v).norm().item(),'rescued_fit_ids':[x['id'] for x in repaired],'damaged_fit_ids':damaged})
    print(patch,checks,flush=True)
if __name__=='__main__':main()
