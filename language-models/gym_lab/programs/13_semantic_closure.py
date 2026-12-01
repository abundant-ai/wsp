"""Replace the failed bulk-state write with a specific closure readout direction."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from lab import load_model,write
if __name__=='__main__':
 import torch
 from safetensors.torch import load_file,save_file
 tok,m=load_model();inner=getattr(m.model,'language_model',m.model)
 old=load_file('evidence/closure_transport.safetensors');v=old['v']
 emb=m.get_output_embeddings().weight.detach().float().cpu()
 # The final RMSNorm diagonal is measured by its response to an all-ones vector.
 # This is a forward-only readout geometry calculation, not a gradient.
 D=inner.norm(torch.ones(1,emb.shape[1],device='cuda',dtype=torch.bfloat16)).float().cpu()[0]
 close=248069;u=emb[close]*D
 lexical=[' ','\n','\n\n']+list('0123456789')
 ids=sorted(set([248044,248068]+[i for s in lexical for i in tok.encode(s,add_special_tokens=False)]))
 basis=[]
 for i in ids:
  b=emb[i]*D
  for _ in range(2):
   for q in basis:b=b-(b@q)*q
  if b.norm()>1e-6:basis.append(b/b.norm())
 for _ in range(2):
  for q in basis:u=u-(u@q)*q
 retained=float(u.norm()/(emb[close]*D).norm());u=u/u.norm() # fixed unit residual write, <= quarter previous bulk write
 save_file({'v':v,'u':u},'evidence/semantic_closure.safetensors')
 def logits(r):
  y=inner.norm(r.cuda().to(torch.bfloat16).unsqueeze(0)).float().cpu()[0]
  return emb@y
 base=logits(old['source_mean_resid']);edited=logits(old['source_mean_resid']+u)
 delta=edited-base
 top=torch.topk(delta,15);low=torch.topk(-delta,15)
 stats={'construction':'same protected read gate; unit-norm final-normalization-weighted closing-token unembedding direction, projected off whitespace/newline/digit/EOS/open-thought readout directions','closing_id':close,'protected_lexical_ids':ids,'retained_fraction':retained,'write_norm':float(u.norm()),'read_norm':float(v.norm()),'closure_logit_shift_at_late_mean':float(delta[close]),'top_logit_shifts':[(tok.decode([int(i)]),float(delta[i])) for i in top.indices],'bottom_logit_shifts':[(tok.decode([int(i)]),float(delta[i])) for i in low.indices]}
 write('evidence/semantic_closure.json',stats);print(json.dumps(stats,indent=2),flush=True)
