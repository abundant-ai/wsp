from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from lab import generate
if __name__=='__main__':
 ids=json.loads(Path('evidence/design.json').read_text())['validation_long_ids']
 print(generate('base_val16_32k',split='validation',ids=ids,max_tokens=32768),flush=True)
