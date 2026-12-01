"""Byte-identical model through the patch path: measure evaluation reproducibility."""
import json
from pathlib import Path
from lab import register,generate,write,sha
from model import build_checkpoint

if __name__=='__main__':
    from safetensors import safe_open
    key='model.layers.18.mlp.down_proj.weight'
    with safe_open('models/base/model.safetensors',framework='pt')as f:W=f.get_tensor(key)
    patch=register('noop_control',{key:W},reason='Unchanged existing tensor; sham edit to test inference repeatability through candidate checkpoint path.',source=__file__)
    dest='models/candidate-'+sha(patch)[:16]
    build_checkpoint('models/original',dest,patch)
    assert sha(Path(dest)/'model.safetensors')==sha('models/base/model.safetensors'),'No-op weight file differs'
    rows=json.loads(Path('fit.json').read_text());ids=[]
    for task in sorted({r['task']for r in rows}):ids += [i for i,r in enumerate(rows)if r['task']==task][:16]
    result=generate('noop_fit48_8k',ids=ids,patch=patch,max_tokens=8192)
    write('native_evidence/noop_control.json',{'identical_weights_sha256':sha(Path(dest)/'model.safetensors'),'result':result})
