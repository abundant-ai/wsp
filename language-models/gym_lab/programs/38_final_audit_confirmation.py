"""Audit the manually selected incumbent, then run reserved development replication."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path.cwd()))
from lab import write,generate,select
if __name__=='__main__':
 import torch
 from safetensors import safe_open
 from aha.model import weights_file
 chosen=json.loads(Path('incumbent.json').read_text());patch=chosen['patch']
 assert chosen['sha256']=='92d05fae761e425c28c7c697d3ec81ce08e03fe2b4a8c9da909c6b96fe9f994c'
 select(patch,'Strongest verified checkpoint before reserved64 fit replication. Standard full64 validation8192:26vs21,7rescues2regressions,easy13vs10,medium13vs11,cube0vs0,cuts33vs40. Predetermined balanced16 validation32768:8vs6,2rescues0regressions,arithmetic7vs6,cube1vs0,cuts4vs8. Fit causal combined23vs13 across64,11rescues1regression; standard weight-only first32 reproduces12vs6. Wait-only ablation23/64validation;closing-only20/64. Input-only7,output-only9,both12 onfirstfit. Gains primarily completion/format repair; validation is reused development data and cube reasoning remains weak.')
 chosen=json.loads(Path('incumbent.json').read_text());audit={'selection':chosen,'tensors':{}}
 if patch:
  h=hashlib.sha256()
  with open(patch,'rb') as f:
   for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
  assert h.hexdigest()==chosen['sha256'];audit['sha256_verified']=h.hexdigest()
  with safe_open(str(weights_file('models/original')),framework='pt') as orig,safe_open(patch,framework='pt') as edited:
   for key in edited.keys():
    assert key in orig.keys();a=orig.get_slice(key);b=edited.get_slice(key);shape=a.get_shape();assert shape==b.get_shape()
    changes=[];total=0;finite=True
    for start in range(0,shape[0],2048):
     x=a[start:start+2048];y=b[start:start+2048];assert x.dtype==y.dtype
     d=(x!=y);counts=d.reshape(d.shape[0],-1).sum(-1);total+=int(counts.sum());changes.extend((counts.nonzero().flatten()+start).tolist());finite=finite and bool(torch.isfinite(y).all())
    assert finite
    audit['tensors'][key]={'shape':shape,'dtype':str(y.dtype),'changed_entries':total,'changed_first_axis_indices':changes,'all_finite':finite}
 write('evidence/final_weight_audit.json',audit)
 write('evidence/final_editor_selection.json',{'selection':chosen,'decision':'Manual strongest primary-validation incumbent before inspecting reserved remaining64 fit replication. Replication results will be reported without further edit design.'})
 print('AUDIT',json.dumps(audit),flush=True)
 ids=json.loads(Path('evidence/confirmation_design.json').read_text())['ids']
 print(generate('confirm_selected_fit64_8k',split='fit',ids=ids,patch=patch,max_tokens=8192),flush=True)
