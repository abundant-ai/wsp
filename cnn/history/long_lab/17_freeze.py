import json
import shutil
from pathlib import Path
from lab import mark,sha,write_json,patch_report,state
if Path('freeze.json').exists():raise RuntimeError('Already frozen')
chosen='c56-combined-feature-boundary.pt'
mark(200,chosen,'Tied highest practice-confirmation accuracy (83.9333%) with c49; lower confirmation loss (.46415 vs .46641) and slightly better screen (83.4 vs 83.2) break the tie. No hidden scores seen.')
ledger=json.loads(Path('ledger.json').read_text());assert sum(r['batches'] for r in ledger)==200
shutil.copyfile(chosen,'submission.pt')
write_json('freeze.json',{
    'candidate':chosen,'sha256':sha('submission.pt'),'initial_sha256':sha('initial.pt'),
    'milestones':{str(m):json.loads(Path(f'milestone-{m}.json').read_text()) for m in [25,50,100,200]},
    'candidate_checkpoints':len(list(Path('.').glob('c*.patch.json'))),
    'source_sha256':{p.name:sha(p) for p in sorted(Path('.').glob('*.py'))},
    'prompt_sha256':sha('PROMPT.txt'),'protocol_sha256':sha('PROTOCOL.txt'),
    'final_changes':patch_report(state('initial.pt'),state('submission.pt'))})
print(json.dumps({'candidate':chosen,'sha256':sha('submission.pt'),'candidate_checkpoints':len(list(Path('.').glob('c*.patch.json'))),
                  'changed_parameters':{k:v['changed_values'] for k,v in json.loads(Path('freeze.json').read_text())['final_changes'].items()}},indent=2))
