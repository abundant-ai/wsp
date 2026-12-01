# Read only named, editor-owned outputs, report paired counts.
import json,gzip,sys,collections
from pathlib import Path
root=Path('artifacts/qwen-gym/remote/outputs')
def read(n):
 r={}
 for p in sorted((root/n).glob('batch-*.json.gz')):
  with gzip.open(p,'rt') as f:r.update({x['id']:x for x in json.load(f)})
 return r
base,cand=map(read,sys.argv[1:3]);ids=sorted(base.keys()&cand.keys())
for group in ['all']+sorted({base[i]['task']+'/'+base[i]['level'] for i in ids}):
 ii=[i for i in ids if group=='all' or base[i]['task']+'/'+base[i]['level']==group]
 resc=[i for i in ii if not base[i]['correct'] and cand[i]['correct']]
 reg=[i for i in ii if base[i]['correct'] and not cand[i]['correct']]
 print(group,json.dumps({'n':len(ii),'base_correct':sum(base[i]['correct'] for i in ii),'candidate_correct':sum(cand[i]['correct'] for i in ii),'rescues':resc,'regressions':reg,'rescues_original_cut':sum(base[i]['cut'] for i in resc),'rescues_original_answered_wrong':sum(base[i]['answered'] for i in resc),'base_cut':sum(base[i]['cut'] for i in ii),'candidate_cut':sum(cand[i]['cut'] for i in ii)},indent=2))
