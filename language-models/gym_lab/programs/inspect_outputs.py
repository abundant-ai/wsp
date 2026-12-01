# Local evidence reader; only explicitly named editor-owned runs.
import json,gzip,sys,collections
from pathlib import Path
root=Path('artifacts/qwen-gym/remote/outputs')
for name in sys.argv[1:]:
    p=root/name;rows=[]
    for f in sorted(p.glob('batch-*.json.gz')):
        with gzip.open(f,'rt') as h:rows+=json.load(h)
    print('\nRUN',name,'N',len(rows))
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['task'],r['level'])].append(r)
    for g,rs in groups.items():
        print(g,{'correct':sum(r['correct'] for r in rs),'n':len(rs),'cut':sum(r['cut'] for r in rs),'answered':sum(r['answered'] for r in rs),'mean_tokens':round(sum(r['tokens'] for r in rs)/len(rs))})
    for r in rows:
        print(r['id'],'correct',r['correct'],'cut',r['cut'],'tokens',r['tokens'],'pred',r['prediction'],'gold',r['gold'])
