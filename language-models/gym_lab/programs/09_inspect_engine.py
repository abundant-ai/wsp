# CPU-only generic engine inspection; no model/GPU allocation and no experiment data.
from pathlib import Path
if __name__=='__main__':
 root=Path('.venv/lib/python3.12/site-packages/vllm')
 for rel in ['v1/worker/gpu/model_runner.py','model_executor/models/qwen3_5.py']:
  p=root/rel;print('LIBRARY',p,flush=True)
  lines=p.read_text().splitlines()
  for i,l in enumerate(lines):
   if 'compute_logits' in l or 'logits_processor' in l or ('lm_head' in l and rel.startswith('v1/')):
    print('\n'.join(f'{j+1}: {lines[j]}' for j in range(max(0,i-4),min(len(lines),i+12))),flush=True)
