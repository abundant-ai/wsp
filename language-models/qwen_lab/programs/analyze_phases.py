import json,gzip,sys
from pathlib import Path

def read(p):
 r=[]
 for f in sorted(Path(p).glob('batch-*.json.gz')):r.extend(json.load(gzip.open(f,'rt')))
 return r
if __name__=='__main__':
 original=read(sys.argv[1]);b={x['id']:x for x in original}
 # Original fit3's exact closing token index, recorded by exact_boundary_states.py.
 close=original[3]['token_ids'][7838]
 for path in sys.argv[1:]:
  rows=read(path);report={'path':path,'n':len(rows),'correct':sum(x['correct'] for x in rows),'completed_correct':sum(x['correct'] and not x['cut'] for x in rows),'closed':sum(close in x['token_ids'] for x in rows),'cut_after_close':sum(x['cut'] and close in x['token_ids'] for x in rows),'cut_before_close':sum(x['cut'] and close not in x['token_ids'] for x in rows)}
  print(json.dumps(report))
  for i,x in enumerate(rows):
   e=x['token_ids'].index(close) if close in x['token_ids'] else None
   print(i,x['id'],'correct',x['correct'],'cut',x['cut'],'close',e,'total',x['tokens'],'pred',x['prediction'])
