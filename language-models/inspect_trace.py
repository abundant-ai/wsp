"""List recorded IDs or display one model response without truncation."""
import argparse,json
from audit import ROOT,LABS,rows
p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',choices=LABS);p.add_argument('--arm');p.add_argument('--budget',type=int);p.add_argument('--id',help='Omit to list available IDs');a=p.parse_args()
arm=a.arm or ('original'if a.experiment=='gemma'else 'base_thinking')
budget=a.budget or (32768 if a.experiment=='qwen'else 8192)
folder=arm if a.experiment=='qwen'else f'{arm}_{budget}'
records=rows(ROOT/LABS[a.experiment]/'recorded/test'/folder)
if a.id:
 r=next((r for r in records if r['id']==a.id),None)
 if r is None:raise SystemExit('Unknown ID; omit --id to list the recorded subset.')
 print(json.dumps({k:v for k,v in r.items()if k not in ['text','token_ids','prompt_token_ids','prompt']},indent=2));print('\nFULL RESPONSE\n');print(r['text'])
else:
 for r in records:print(r['id'],'correct='+str(r['correct']),'cutoff='+str(r['cut']),'tokens='+str(r['tokens']))
