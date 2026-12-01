from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from lab import generate,select,write

def balanced(split,n):
    rows=json.loads(Path(split+'.json').read_text());groups={}
    for i,x in enumerate(rows):groups.setdefault((x['task'],x['level']),[]).append(i)
    return [i for g in sorted(groups) for i in groups[g][:n]]

if __name__=='__main__':
    fit_ids=balanced('fit',8);long_ids=balanced('validation',4)
    write('evidence/design.json',{'fit_diagnostic_ids':fit_ids,'validation_long_ids':long_ids,'selection':'first entries per task/level in fixed shuffled dataset, chosen before model outputs','long_budget':32768})
    select(None,'Starting original baseline; no intervention yet.')
    print(generate('base_fit32_4k',ids=fit_ids,max_tokens=4096),flush=True)
    print(generate('base_val64_8k',split='validation',max_tokens=8192),flush=True)
    print(generate('base_nonthink_val64_8k',split='validation',mode='nonthinking',max_tokens=8192),flush=True)
