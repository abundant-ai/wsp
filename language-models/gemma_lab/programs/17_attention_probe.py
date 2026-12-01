"""Causal strength tests of the inspected late symbol/color retrieval head."""
import json
from pathlib import Path
from lab import register,generate,write

if __name__=='__main__':
    import torch
    from safetensors import safe_open
    torch.set_grad_enabled(False)
    key='model.layers.23.self_attn.o_proj.weight'
    with safe_open('models/base/model.safetensors',framework='pt')as f:original=f.get_tensor(key)
    assert tuple(original.shape)==(1152,1024)
    paths={}
    for name,scale in [('retrieval_head_up',1.25),('retrieval_head_down',.75)]:
        W=original.clone();W[:,256:512]=(W[:,256:512].float()*scale).to(W.dtype)
        paths[name]=register(name,{key:W},reason=f'Layer23 head1 attends to source negation, named entities and colors as well as prior generated answers and BOS. Test scaling its output contribution by {scale}. Head selection uses inspected attention positions, not total source mass alone. This does not isolate source tokens or prove a retrieval mechanism; opposite direction is a causal control.',source=__file__)
    del W,original
    rows=json.loads(Path('fit.json').read_text());ids=[]
    for task in sorted({r['task']for r in rows}):ids += [i for i,r in enumerate(rows)if r['task']==task][:16]
    result={}
    for name,patch in paths.items():
        result[name]=generate(name+'_fit48_2k',ids=ids,patch=patch,max_tokens=2048)
        write('native_evidence/attention_probe.json',result)
