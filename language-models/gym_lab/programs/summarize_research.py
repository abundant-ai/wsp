"""Summarize only explicitly named editor-owned runs; never enumerate parent outputs."""
from pathlib import Path
import json,gzip,statistics
ROOT=Path('artifacts/qwen-gym/remote/outputs')
NAMES=['base_val64_8k','base_nonthink_val64_8k','offset2_weight_val64_8k','waitonly_weight_val64_8k','waitoffset_weight_val64_8k','base_val16_32k','waitoffset_weight_val16_32k','confirm_original_fit64_8k','confirm_selected_fit64_8k']
def rows(name):
 return [x for p in sorted((ROOT/name).glob('batch-*.json.gz')) for x in json.load(gzip.open(p,'rt'))]
def metrics(xs):
 return {'n':len(xs),'correct':sum(x['correct'] for x in xs),'cut':sum(x['cut'] for x in xs),'answered':sum(x['answered'] for x in xs),'mean_tokens':round(statistics.mean(x['tokens'] for x in xs),1) if xs else None}
def paired(base,candidate):
 a={x['id']:x for x in rows(base)};b={x['id']:x for x in rows(candidate)};ids=sorted(a.keys()&b.keys())
 rescues=[i for i in ids if not a[i]['correct'] and b[i]['correct']];regressions=[i for i in ids if a[i]['correct'] and not b[i]['correct']]
 return {'n':len(ids),'rescues':rescues,'regressions':regressions,'rescues_original_cut':sum(a[i]['cut'] for i in rescues),'rescues_original_terminated':sum(not a[i]['cut'] for i in rescues)}
if __name__=='__main__':
 result={}
 for name in NAMES:
  xs=rows(name)
  if not xs:continue
  result[name]={'all':metrics(xs),'strata':{f'{t}/{l}':metrics([x for x in xs if x['task']==t and x['level']==l]) for t,l in sorted({(x['task'],x['level']) for x in xs})}}
 result['paired_primary']=paired('base_val64_8k','waitoffset_weight_val64_8k')
 result['paired_long']=paired('base_val16_32k','waitoffset_weight_val16_32k')
 result['paired_confirmation']=paired('confirm_original_fit64_8k','confirm_selected_fit64_8k')
 Path('gym_lab/programs/RESEARCH_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
