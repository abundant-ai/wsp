"""Read installed generic architecture source only; no model edits or external access."""
from pathlib import Path
import sys,inspect,json
sys.path.insert(0,str(Path.cwd()))
from lab import write
if __name__=='__main__':
 import transformers.models.qwen3_5.modeling_qwen3_5 as hf
 import vllm.model_executor.layers.fla.ops as ops
 import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as va
 entries={}
 for mod in [hf,va]:
  entries[mod.__name__]=inspect.getsource(mod)
 write('evidence/decay_architecture_source.json',entries)
 for name,source in entries.items():
  lines=source.splitlines();found=set()
  for i,line in enumerate(lines):
   if any(term in line for term in ['A_log','dt_bias','in_proj_ba','in_proj_a','gdn_gating']):
    found.update(range(max(0,i-3),min(len(lines),i+5)))
  print(name)
  for i in sorted(found):print(i+1,lines[i])
