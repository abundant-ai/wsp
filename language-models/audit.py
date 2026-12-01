"""Recompute headline counts and paired changes from all saved final responses."""
import gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LABS={'qwen':'qwen_lab','gym':'gym_lab','gemma':'gemma_lab'}
def rows(folder):
 out=[]
 for p in sorted(folder.glob('batch-*.json.gz')):
  with gzip.open(p,'rt') as f:out.extend(json.load(f))
 if not out or len({r['id'] for r in out})!=len(out):raise AssertionError(f'Empty/duplicate records: {folder}')
 return out

def main():
 configurations=[('qwen',None,{'base_thinking':85,'edited_thinking':120,'base_nonthinking':123},256),('gym',8192,{'base_thinking':87,'edited_thinking':104,'legacy_thinking':76,'base_nonthinking':70},256),('gym',32768,{'base_thinking':28,'edited_thinking':36,'legacy_thinking':23,'base_nonthinking':20},64),('gemma',8192,{'original':235,'edited':237,'noop':235},510),('gemma',28672,{'original':41,'edited':41,'noop':41},96)]
 for lab,budget,expected,n in configurations:
  arms={a:rows(ROOT/LABS[lab]/'recorded/test'/(a if budget is None else f'{a}_{budget}'))for a in expected}
  for arm,records in arms.items():
   assert len(records)==n,(lab,budget,arm,len(records))
   assert sum(r['correct']for r in records)==expected[arm]
   assert all(isinstance(r['text'],str)and isinstance(r['token_ids'],list)and len(r['token_ids'])==r['tokens'] for r in records)
  base='original' if lab=='gemma' else 'base_thinking';edit='edited' if lab=='gemma' else 'edited_thinking'
  a={r['id']:r for r in arms[base]};b={r['id']:r for r in arms[edit]};assert a.keys()==b.keys()
  for records in arms.values():
   assert [r['id']for r in records]==[r['id']for r in arms[base]]
  assert all(a[k]['prompt']==b[k]['prompt'] and a[k]['gold']==b[k]['gold'] for k in a)
  rescued=[k for k in a if not a[k]['correct']and b[k]['correct']];lost=[k for k in a if a[k]['correct']and not b[k]['correct']]
  if lab=='qwen':assert len(rescued)==53 and len(lost)==18 and all(a[k]['cut']for k in rescued)
  if lab=='gemma':
   no={r['id']:r for r in arms['noop']};assert all(a[k]['token_ids']==no[k]['token_ids']for k in a)
   assert all(r['prompt_protocol']=='native_chat_token_ids_v2'for records in arms.values()for r in records)
   assert not {'gsm8k_test_260','test_basic_arithmetic_medium_11'}&set(a)
  print(json.dumps({'experiment':lab,'budget':budget or 32768,'n':n,'correct':expected,'rescued':len(rescued),'regressed':len(lost)}))
 print('Passed: exact recorded counts, ID alignment, original/edit prompts, token lengths, Qwen rescue classification, Gemma no-op identity and excluded IDs.')
if __name__=='__main__':main()
