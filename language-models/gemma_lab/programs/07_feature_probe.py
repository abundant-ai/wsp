"""Three manually chosen causal tests of native MLP features; no sweep/solver."""
import json
from pathlib import Path
from lab import register,generate,write

if __name__=='__main__':
    import torch
    from safetensors.torch import load_file
    torch.set_grad_enabled(False)
    original=load_file('models/base/model.safetensors')
    # L18:6413 activates during numerical expressions on both successes/failures.
    # L23:4661 inhibits numeric/space readouts; do not assume either is an error neuron.
    plans=[('numeric_feature_double',18,6413,2.0),
           ('numeric_feature_ablate',18,6413,0.0),
           ('numeric_inhibitor_ablate',23,4661,0.0)]
    patches={}
    for name,layer,column,scale in plans:
        key=f'model.layers.{layer}.mlp.down_proj.weight'
        W=original[key].clone();W[:,column]=(W[:,column].float()*scale).to(W.dtype)
        patches[name]=register(name,{key:W},reason=f'Causal test of inspected native feature {layer}:{column}: output column scaled by {scale}. Selected from fit activation contrasts and token/context inspection; association is not assumed causal. No optimization or new parameters.',source=__file__)
    del original,W
    rows=json.loads(Path('fit.json').read_text());ids=[]
    for t in sorted({r['task']for r in rows}):ids += [i for i,r in enumerate(rows)if r['task']==t][:16]
    result={}
    for name,patch in patches.items():result[name]=generate(name+'_fit48_8k',ids=ids,patch=patch,max_tokens=8192)
    write('native_evidence/feature_probe.json',result)
