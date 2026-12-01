"""Manually specified semantic negation intervention and opposite-sign control."""
import json
from pathlib import Path
from lab import register,generate,write

if __name__=='__main__':
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    torch.set_grad_enabled(False)
    tok=AutoTokenizer.from_pretrained('models/base')
    state=load_file('models/base/model.safetensors')
    key='model.embed_tokens.weight';E=state[key]
    def one(s):
        ids=tok.encode(s,add_special_tokens=False);assert len(ids)==1,(s,ids)
        return ids[0]
    # Difference of existing antonym embeddings; no answer labels enter the edit.
    contrasts=[(' negative',' positive'),(' minus',' plus')]
    d=torch.stack([E[one(a)].float()/E[one(a)].float().norm()-E[one(b)].float()/E[one(b)].float().norm() for a,b in contrasts]).mean(0)
    d=d/d.norm()
    patches={}
    for sign,label in [(1,'negation_plus'),(-1,'negation_opposite')]:
        edited=E.clone()
        for word in ['-(',' -(']:
            i=one(word);v=E[i].float();q=v/v.norm()+sign*.25*d
            edited[i]=(q/q.norm()*v.norm()).to(E.dtype)
        patches[label]=register(label,{key:edited},reason='Observed dropped unary negation. Add quarter-strength unit semantic negative-minus-positive direction to two compound unary-minus/open-parenthesis rows, preserving norms. Opposite-sign arm tests causality. No gold answers or optimization used.',source=__file__)
    del E,state,edited
    rows=json.loads(Path('fit.json').read_text());ids=[]
    for t in sorted({r['task']for r in rows}):ids += [i for i,r in enumerate(rows)if r['task']==t][:16]
    result={}
    for label,patch in patches.items():
        result[label]=generate(label+'_fit48_8k',ids=ids,patch=patch,max_tokens=8192)
    write('native_evidence/negation_probe.json',result)
