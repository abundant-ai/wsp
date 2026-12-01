from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from lab import register,generate,write
if __name__=='__main__':
 import torch
 from safetensors import safe_open
 from safetensors.torch import load_file
 from aha.model import weights_file
 torch.set_grad_enabled(False)
 data=load_file('evidence/closing_offset.safetensors');delta=data['delta'];key='model.language_model.embed_tokens.weight'
 ids=json.loads(Path('evidence/wait_token_design.json').read_text())['wait_ids']
 with safe_open(str(weights_file('models/original')),framework='pt') as f:E=f.get_tensor(key)
 stats=[]
 for token,scale in [(i,-2) for i in ids]:
  old=E[token].float().clone();desired=scale*delta;E[token]=(old+desired).to(E.dtype);actual=E[token].float()-old
  stats.append({'token':token,'scale':scale,'actual_delta_norm':float(actual.norm()),'rounding_relative_error':float((actual-desired).norm()/desired.norm()),'actual_mean_logit_offset':float(data['mean_final_state']@actual),'changed_entries':int((actual!=0).sum())})
 write('evidence/wait_only_translation.json',{'rows':stats,'causal_evidence':'combined firstfit12vs6, freshfit11vs7; Wait-only10vs6 and8vs7; opposite Wait amplification0/32 with32loops. Input and output tied effects simulated and execution counted.'})
 patch=register('wait_minus4_only',{key:E},reason='Ablation of combined candidate: suppress Wait forms only by four mean logit units. Causal fit18/64 vs13/64,9rescues4regressions; validation isolates whether the closure addition helps or hurts. Fixed same direction/strength, no parameter search.',source=__file__)
 del E
 fitids=json.loads(Path('evidence/design.json').read_text())['fit_diagnostic_ids']
 print(generate('waitonly_weight_fit32_4k',ids=fitids,patch=patch,max_tokens=4096),flush=True)
 print(generate('waitonly_weight_val64_8k',split='validation',patch=patch,max_tokens=8192),flush=True)
