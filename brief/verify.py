"""Check source identities, exported arithmetic, and figure completeness."""
import argparse,hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--source-root',type=Path,help='Optional original workspace for historical source-hash verification');args=parser.parse_args()
H=Path(__file__).resolve().parent;D=json.loads((H/'data.json').read_text())
for row in D['cnn']:
 assert abs(row['after']-row['before']-row['gain'])<1e-8
 assert row['ci'][0]<=row['gain']+1e-5 and row['ci'][1]>=row['gain']-1e-5
assert [D['qwen']['arms'][a]['correct']for a in ['base_thinking','edited_thinking','base_nonthinking']]==[85,120,123]
assert sum(D['qwen_failure_categories']['rescues'].values())==D['qwen']['rescued']==53
assert sum(D['qwen_failure_categories']['regressions'].values())==D['qwen']['regressed']==18
for budget,p in D['gym'].items():
 for name,arm in p['arms'].items():
  assert sum(t['correct']for t in arm['by_task'].values())==arm['correct']
  assert sum(t['n']for t in arm['by_task'].values())==arm['n']
for budget,p in D['gemma'].items():
 for arm in ['original','noop','edited']:
  assert sum(x['n']for x in p['counts'][arm].values())==(510 if budget=='8192'else 96)
assert sum(x['correct']for x in D['gemma']['8192']['counts']['edited'].values())==237
index=json.loads((H/'figure_index.json').read_text());assert len(index)==14
for item in index:
 p=H/'figures'/item['file'];assert p.with_suffix('.png').stat().st_size>10000;ET.parse(p.with_suffix('.svg'))
checked=0
for path,digest in D['sources'].items():
 if args.source_root is None:continue
 p=args.source_root/path
 if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==digest;checked+=1
print(f'Passed: numerical consistency, 14 PNG/SVG figure pairs, {checked} available source hashes.')
