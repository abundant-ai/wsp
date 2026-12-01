"""Reserved confirmation after freezing; no opportunity to edit or reselect."""
import json
import numpy as np
from pathlib import Path
import torch
from lab import probe,sha,write_json

freeze=json.loads(Path('freeze.json').read_text())
assert sha('submission.pt')==freeze['sha256']
for checkpoint,name in [('initial.pt','confirmation-initial'),('submission.pt','confirmation-edited')]:
    probe(checkpoint,name=name,data_path='confirmation.pt',confirmation=True,
          hypothesis='Reserved fresh-practice comparison after irrevocable candidate selection.')
a=torch.load('diagnostics/confirmation-initial.pt',weights_only=True)
b=torch.load('diagnostics/confirmation-edited.pt',weights_only=True)
ok_a=a['pred']==a['y'];ok_b=b['pred']==b['y']
delta=(ok_b.double()-ok_a.double()).numpy();rng=np.random.default_rng(202)
ci=np.quantile([rng.choice(delta,len(delta),replace=True).mean()*100 for _ in range(4000)],[.025,.975])
report={'initial_accuracy_pct':float(ok_a.double().mean()*100),
        'edited_accuracy_pct':float(ok_b.double().mean()*100),'gain_pp':float(delta.mean()*100),
        'fixed':int((~ok_a&ok_b).sum()),'regressed':int((ok_a&~ok_b).sum()),
        'paired_bootstrap_95_ci_pp':ci.tolist(),'submission_sha256':sha('submission.pt')}
write_json('confirmation.json',report);print(json.dumps(report,indent=2))
