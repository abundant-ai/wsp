from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from lab import select,generate
if __name__=='__main__':
 patch='patches/wait_minus4_closing_plus2.safetensors'
 select(patch,'All64 validation8192:26/64 vs original21/64,7rescues2regressions; easy13vs10,medium13vs11,cube0vs0; cuts33vs40. Both original and candidate standard engine, identical prompts/sampling/grading. Fit causal combined23vs13 across64,11rescues1regression; opposite Wait amplification fails. This is a development validation gain, primarily completion/format repair, not established better cube reasoning. Long-budget check pending.')
 ids=json.loads(Path('evidence/design.json').read_text())['validation_long_ids']
 print(generate('waitoffset_weight_val16_32k',split='validation',ids=ids,patch=patch,max_tokens=32768),flush=True)
