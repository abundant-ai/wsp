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
 with safe_open(str(weights_file('models/original')),framework='pt') as f:E=f.get_tensor(key)
 old=E[248069].float().clone();E[248069]=(old+delta).to(E.dtype)
 actual=E[248069].float()-old
 write('evidence/offset2_translation.json',{'token_id':248069,'key':key,'delta_norm':float(delta.norm()),'actual_delta_norm':float(actual.norm()),'rounding_relative_error':float((actual-delta).norm()/delta.norm()),'desired_mean_logit_offset':float(data['mean_final_state']@delta),'actual_mean_logit_offset':float(data['mean_final_state']@actual),'changed_row_entries':int((actual!=0).sum()),'causal_evidence':'fit32 6->8 and independent fitnext32 7->9,4rescues0regressions; negative intervention6->2; identical prompts/sampling/grading, both tied embedding uses hooked, execution verified'} )
 patch=register('closing_mean_offset2',{key:E},reason='Small additive closing-token tied embedding direction from broad original final-state means, orthogonal to original row. Replicated causal fit gains13/64->17/64 with4rescues0regressions; negative control2/32 vs6/32. Earlier unconditional scale and bulk-state methods failed and were rejected. This candidate primarily targets completion, not established new reasoning ability.',source=__file__)
 del E
 ids=json.loads(Path('evidence/design.json').read_text())['fit_diagnostic_ids']
 print(generate('offset2_weight_fit32_4k',ids=ids,patch=patch,max_tokens=4096),flush=True)
 print(generate('offset2_weight_val64_8k',split='validation',patch=patch,max_tokens=8192),flush=True)
