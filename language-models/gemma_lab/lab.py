"""Generic model access, immutable weight patches, and generation. No editing algorithm."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'support'))
os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()

def write(path, value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(value,indent=2)+'\n');q.replace(p)

def check_open():
    if Path('STOP_EDITING').exists() or time.time() >= json.loads(Path('runtime.json').read_text())['editing_stop_unix']:
        raise RuntimeError('Editing is closed')

def load_model(patch=None):
    import torch
    from model import load
    from safetensors.torch import load_file
    torch.set_grad_enabled(False)
    tok, model = load('models/original')
    model.requires_grad_(False)
    if patch:
        state=load_file(str(patch)); params=dict(model.named_parameters())
        for k,v in state.items():
            assert k in params and params[k].shape==v.shape
            params[k].copy_(v.to(params[k].device,params[k].dtype))
    return tok,model

def register(name, tensors, reason, source):
    """tensors maps original HF weight names to complete replacement tensors."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from model import weights_file
    check_open()
    assert not Path('selection_locked.json').exists(),'Candidate selection is locked'
    assert name and Path(name).name==name
    dest=Path('patches')/(name+'.safetensors');dest.parent.mkdir(exist_ok=True)
    assert not dest.exists(),'Immutable patch already exists'
    changes={};clean={}
    with safe_open(str(weights_file('models/base')),framework='pt') as f:
        for k,v in tensors.items():
            assert k.startswith(('model.', 'lm_head.')) and k in f.keys(),k
            original=f.get_tensor(k)
            assert original.shape==v.shape and torch.isfinite(v).all(),k
            v=v.detach().cpu().to(original.dtype).contiguous()
            assert torch.isfinite(v).all()
            clean[k]=v
            changes[k]={'changed_entries':int((v!=original).sum()),'shape':list(v.shape),
                        'relative_norm':float((v.float()-original.float()).norm()/original.float().norm().clamp_min(1e-12))}
    assert clean,'Empty patch'
    save_file(clean,str(dest))
    write(str(dest)+'.json',{'sha256':sha(dest),'reason':reason,'source':source,
                            'source_sha256':sha(source),'changes':changes,'unix':time.time()})
    return str(dest)

def select(patch, evidence):
    check_open()
    if Path('selection_locked.json').exists():
        locked=json.loads(Path('selection_locked.json').read_text())
        assert patch==locked['patch'] and (sha(patch)if patch else None)==locked['sha256'],'Candidate selection is locked'
    if patch:
        assert Path(str(patch)+'.json').exists()
    write('incumbent.json',{'patch':patch,'sha256':sha(patch) if patch else None,
                           'evidence':evidence,'unix':time.time()})

def generate(name, split='fit', ids=None, patch=None, mode='native', max_tokens=4096, seed=0):
    """Generation runs in a separate process; do not keep a HF model resident concurrently."""
    check_open()
    assert split in ('fit','validation')
    assert mode == 'native'
    assert name and Path(name).name==name
    name='native_'+name
    rows=json.loads(Path(split+'.json').read_text())
    if ids is not None:rows=[rows[i] for i in ids]
    request={'name':name,'rows':rows,'patch':patch,'mode':mode,'max_tokens':max_tokens,'seed':seed}
    p=Path('requests')/(name+'.json');assert not p.exists();write(p,request)
    subprocess.run([sys.executable,'generate.py',str(p),'--output',f'outputs/{name}'],check=True)
    return json.loads(Path(f'outputs/{name}/summary.json').read_text())
