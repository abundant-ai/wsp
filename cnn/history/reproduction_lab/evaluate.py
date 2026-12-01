"""Parent-side evaluation after immutable freeze and GPU deletion."""
import hashlib
import json
from pathlib import Path
import sys
import time
import torch
import numpy as np
from model import load

ROOT = Path(__file__).resolve().parents[1]
P = ROOT/'artifacts/cnn-reproduction/remote'
R = ROOT/'results/cnn-reproduction.json'

@torch.inference_mode()
def main():
    if R.exists():
        print('Existing final evaluation retained'); return
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    freeze = json.loads((P/'freeze.json').read_text())
    assert hashlib.sha256((P/'submission.pt').read_bytes()).hexdigest() == freeze['sha256']
    life = json.loads((P.parent/'control/lifecycle.json').read_text())
    assert life['deleted'], 'Evaluate only after editor GPU is deleted'
    source = ROOT/'artifacts/feature-run/input/initial.pt'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == 'cc6650dfdc921fc3dcdbe5ddba3bbb9cee153f225aad237388dbb2d79cf2d456'
    models = {'initial': load(source), 'edited': load(P/'submission.pt')}
    report = {'freeze': freeze, 'evaluation_unix': time.time(), 'splits': {},
        'reference_kind': 'Previously measured epoch-15 aggregate; reference weights never loaded',
        'limitation': 'Exploratory: these held-out splits were used in previous studies',
        'prompt_sha256': hashlib.sha256((ROOT/'reproduction_lab/PROMPT.txt').read_bytes()).hexdigest(),
        'prompt_framing': 'User-requested known-success premise, not independently established for this CNN',
        'lifecycle': life}
    refs = {'confirmation':87.9, 'holdout':87.1, 'official':86.32}
    for name, ref in refs.items():
        d = torch.load(ROOT/'artifacts/feature-run/evaluation-input'/f'{name}.pt', weights_only=True)
        z = {k:torch.cat([m(x).cpu() for x in d['x'].split(512)]) for k,m in models.items()}
        a = z['initial'].argmax(1)==d['y']; b = z['edited'].argmax(1)==d['y']
        fixed = int((~a & b).sum()); lost = int((a & ~b).sum()); n = len(a)
        draw = np.random.default_rng(505).multinomial(n,[fixed/n,lost/n,1-(fixed+lost)/n],size=10000)
        report['splits'][name] = {'examples':n, 'initial_pct':float(a.double().mean()*100),
            'edited_pct':float(b.double().mean()*100), 'gain_pp':100*(fixed-lost)/n,
            'reference_pct':ref, 'gap_to_reference_pp':ref-float(b.double().mean()*100),
            'rescued':fixed, 'regressed':lost,
            'paired_bootstrap_ci95_pp':np.quantile((draw[:,0]-draw[:,1])*100/n,[.025,.975]).tolist()}
        torch.save({'y':d['y'], **z}, P.parent/'control'/f'{name}-predictions.pt')
    report['changed_parameters'] = {k:int((v != models['edited'].state_dict()[k]).sum())
                                    for k,v in models['initial'].state_dict().items()}
    R.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['splits'], indent=2))

if __name__ == '__main__':
    main()
