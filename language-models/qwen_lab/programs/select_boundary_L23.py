"""Commit the first candidate only after its full-budget paired validation gain is verified."""
import json,gzip
from pathlib import Path
from lab import select,write,sha

def read(name):
    rows=[]
    for p in sorted(Path('outputs',name).glob('batch-*.json.gz')):rows.extend(json.load(gzip.open(p,'rt')))
    return rows
if __name__=='__main__':
    b={x['id']:x for x in read('baseline_validation_32k')};e=read('boundary_L23_validation_32k')
    assert len(b)==64 and len(e)==64
    base=sum(x['correct'] for x in b.values());edit=sum(x['correct'] for x in e)
    report={'base_correct':base,'edited_correct':edit,'n':64,'rescued':[x['id'] for x in e if x['correct'] and not b[x['id']]['correct']],'damaged':[x['id'] for x in e if b[x['id']]['correct'] and not x['correct']],'base_cut':sum(x['cut'] for x in b.values()),'edited_cut':sum(x['cut'] for x in e),'base_loops':sum(x['loop_onset'] is not None for x in b.values()),'edited_loops':sum(x['loop_onset'] is not None for x in e),'base_completed_correct':sum(x['correct'] and not x['cut'] for x in b.values()),'edited_completed_correct':sum(x['correct'] and not x['cut'] for x in e)}
    write('evidence/L23_boundary_validation_pairs.json',report)
    summary=json.loads(Path('outputs/boundary_L23_validation_32k/summary.json').read_text())
    assert summary['sampling']['max_tokens']==32768
    assert summary['patch_sha256']==sha('patches/L23_boundary_redirect.safetensors')
    assert edit>base,'Do not select a no-gain candidate'
    select('patches/L23_boundary_redirect.safetensors',json.dumps(report)+'; full32768-token matched graphengine and unchanged sampling; causal fit runtime gain; rank-one exact-boundary intervention.')
    print(json.dumps(report),flush=True)
