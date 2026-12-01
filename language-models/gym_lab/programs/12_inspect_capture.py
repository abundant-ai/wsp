# CPU-only installed generic vLLM implementation inspection.
from pathlib import Path
import ast
if __name__=='__main__':
 root=Path('.venv/lib/python3.12/site-packages/vllm')
 for rel in ['v1/worker/gpu/model_runner.py','v1/worker/gpu_worker.py','v1/worker/gpu/cudagraph_utils.py']:
  p=root/rel
  if not p.exists():continue
  src=p.read_text();lines=src.splitlines();tree=ast.parse(src)
  print('LIBRARY',rel,flush=True)
  for node in ast.walk(tree):
   if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in ['capture_model','compile_or_warm_up_model','capture','capture_graphs']:
    print('\n'.join(f'{i+1}: {lines[i]}' for i in range(node.lineno-1,node.end_lineno)),flush=True)
  for i,l in enumerate(lines):
   if ('cudagraph' in l.lower() and ('import' in l or 'self.' in l or 'class ' in l)):
    print(f'{i+1}: {l}',flush=True)
