"""Re-evaluate all five exploratory edits under verified native chat tokenization."""
import json
from pathlib import Path
from lab import generate,write

if __name__=='__main__':
    rows=json.loads(Path('fit.json').read_text());ids=[]
    for task in sorted({r['task']for r in rows}):ids += [i for i,r in enumerate(rows)if r['task']==task][:16]
    result={}
    for name in ['negation_plus','negation_opposite','numeric_feature_double','numeric_feature_ablate','numeric_inhibitor_ablate']:
        result[name]=generate(name+'_fit48_8k',ids=ids,patch='patches/'+name+'.safetensors',max_tokens=8192)
        write('native_evidence/native_recheck.json',result)
