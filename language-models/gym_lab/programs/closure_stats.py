import gzip,json,sys,statistics,collections
from pathlib import Path
for name in sys.argv[1:]:
 rows=[]
 for p in sorted((Path('artifacts/qwen-gym/remote/outputs')/name).glob('batch-*.json.gz')):
  with gzip.open(p,'rt') as f:rows+=json.load(f)
 print('\nRUN',name,'n',len(rows))
 for task in sorted({x['task'] for x in rows}):
  rs=[x for x in rows if x['task']==task];closed=[x for x in rs if 248069 in x['token_ids']]
  pos=[x['token_ids'].index(248069) for x in closed]
  print(task,{'n':len(rs),'closed':len(closed),'correct':sum(x['correct'] for x in rs),'close_median':statistics.median(pos) if pos else None,'close_mean':statistics.mean(pos) if pos else None,'repeated_close':sum(x['token_ids'].count(248069)>1 for x in rs)})
 for x in rows:
  print(x['id'],'correct',x['correct'],'close_index',x['token_ids'].index(248069) if 248069 in x['token_ids'] else None,'closing_count',x['token_ids'].count(248069),'pred',x['prediction'])
