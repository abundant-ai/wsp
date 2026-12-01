"""Predeclared remaining fit-set replication; no feature construction or tuning."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from lab import generate,write
if __name__=='__main__':
 rows=json.loads(Path('fit.json').read_text());groups={}
 for i,x in enumerate(rows):groups.setdefault((x['task'],x['level']),[]).append(i)
 ids=[i for g in sorted(groups) for i in groups[g][16:]]
 assert len(ids)==64
 write('evidence/confirmation_design.json',{'ids':ids,'row_ids':[rows[i]['id'] for i in ids],'selection':'remaining16 per task/level, not used in recorded-state construction or prior generations','budget':8192,'purpose':'final replication on unused development examples; not sealed test; original outputs will not guide new edits'})
 print(generate('confirm_original_fit64_8k',split='fit',ids=ids,max_tokens=8192),flush=True)
