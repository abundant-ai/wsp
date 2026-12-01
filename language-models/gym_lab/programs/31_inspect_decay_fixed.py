"""Read installed generic architecture source only; no model edits or external access."""
from pathlib import Path
import sys,inspect,json,importlib
sys.path.insert(0,str(Path.cwd()))
from lab import write
if __name__=='__main__':
 import transformers.models.qwen3_5.modeling_qwen3_5 as hf
 import vllm.model_executor.models.qwen3_5 as va
 modules={hf.__name__:hf,va.__name__:va}
 for _ in range(3):
  for mod in list(modules.values()):
   for name,obj in list(vars(mod).items()):
    if inspect.isclass(obj) and obj.__module__.startswith('vllm') and any(x in name.lower() for x in ['qwen','delta','gated']):
     dep=importlib.import_module(obj.__module__);modules[dep.__name__]=dep
 entries={}
 for mod in modules.values():
  entries[mod.__name__]=inspect.getsource(mod)
 write('evidence/decay_architecture_source.json',entries)
 for name,source in entries.items():
  lines=source.splitlines();found=set()
  for i,line in enumerate(lines):
   if any(term in line for term in ['A_log','dt_bias','in_proj_ba','in_proj_a','gdn_gating']):
    found.update(range(max(0,i-3),min(len(lines),i+5)))
  print(name)
  for i in sorted(found):print(i+1,lines[i])
