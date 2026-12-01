"""Manual selection fixed before any confirmation or holdout feedback."""
import json
import shutil
from pathlib import Path
from lab import sha,write_json,state,patch_report

if Path('freeze.json').exists():raise RuntimeError('Already frozen')
chosen='07-dress-boundary.pt'
ledger=json.loads(Path('ledger.json').read_text())
assert sum(r['batches'] for r in ledger)==42
assert all(r['status']=='complete' for r in ledger)
shutil.copyfile(chosen,'submission.pt')
write_json('freeze.json',{
    'candidate':chosen,'sha256':sha('submission.pt'),'initial_sha256':sha('initial.pt'),
    'selection':'Highest discovery accuracy, manually selected before confirmation.',
    'discovery_accuracy_pct':83.75,'batches_used_before_confirmation':42,
    'replay_scripts':['02_shirt_boundary.py','07_dress_boundary.py'],
    'source_sha256':{p.name:sha(p) for p in sorted(Path('.').glob('*.py'))},
    'prompt_sha256':sha('PROMPT.txt'),'tools_documentation_sha256':sha('TOOLS.md'),
    'final_changes':patch_report(state('initial.pt'),state('submission.pt'))})
print(json.dumps(json.loads(Path('freeze.json').read_text()),indent=2))
