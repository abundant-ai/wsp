"""Author-only scoring after the manual editor freezes a submission.

The final checkpoint is loaded only here for predictions; its tensors are never
printed or supplied to the editing environment.
"""
import json
from pathlib import Path

import numpy as np
import torch

from experiment import digest, get_data, write_json
from manual_lab.model import load

ROOT=Path(__file__).resolve().parent
EDITOR=ROOT/'artifacts/manual-editor'
AUTHOR=ROOT/'artifacts/manual-author'


@torch.inference_mode()
def predictions(model,x):
    zz=[];nonzero=[]
    for batch in x.split(512):
        _,b,z=model.activations(batch)
        zz.append(z)
        nonzero.append((b[:,0]!=0).flatten(1).any(1))
    return torch.cat(zz),torch.cat(nonzero)


def comparison(before,after,y):
    before_ok=(before.argmax(1)==y).numpy()
    after_ok=(after.argmax(1)==y).numpy()
    delta=after_ok.astype(float)-before_ok.astype(float)
    rng=np.random.default_rng(401)
    boot=[rng.choice(delta,len(delta),replace=True).mean()*100 for _ in range(2000)]
    return {'before_accuracy_pct':float(before_ok.mean()*100),
            'after_accuracy_pct':float(after_ok.mean()*100),
            'gain_pp':float(delta.mean()*100),
            'paired_bootstrap_95_ci_pp':np.quantile(boot,[.025,.975]).tolist(),
            'fixed':int((~before_ok & after_ok).sum()),
            'regressed':int((before_ok & ~after_ok).sum()),
            'per_class':[{'class_id':i,
                          'before_accuracy_pct':float(before_ok[y.numpy()==i].mean()*100),
                          'after_accuracy_pct':float(after_ok[y.numpy()==i].mean()*100)} for i in range(10)]}


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    freeze=json.loads((EDITOR/'freeze.json').read_text())
    protocol=json.loads((AUTHOR/'protocol.json').read_text())
    paths={'initial':EDITOR/'initial.pt','manual':EDITOR/'submission.pt',
           'final_reference':AUTHOR/'seed-101/epoch-15.pt'}
    if digest(paths['manual'])!=freeze['sha256']:
        raise ValueError('Frozen manual candidate changed')
    if digest(paths['initial'])!=protocol['checkpoint_sha256']['seed-101/epoch-3.pt']:
        raise ValueError('Starting checkpoint changed')
    if digest(paths['final_reference'])!=protocol['checkpoint_sha256']['seed-101/epoch-15.pt']:
        raise ValueError('Reference checkpoint changed')
    hashes={k:digest(v) for k,v in paths.items()}
    lock=AUTHOR/'manual-evaluation-lock.json'
    if lock.exists() and json.loads(lock.read_text())!=hashes:
        raise RuntimeError('A different manual candidate was already scored')
    write_json(lock,hashes)
    models={k:load(v) for k,v in paths.items()}
    report={'seed':101,'starting_epoch':3,'reference_epoch':15,
            'method':'Assistant-authored direct patch: enclosed-dark-region detector for sandals',
            'freeze':freeze,'checkpoint_hashes':hashes,
            'probe_ledger':json.loads((EDITOR/'ledger.json').read_text()),
            'causal_check':json.loads((EDITOR/'causal-check.json').read_text()),'splits':{}}
    holdout=torch.load(AUTHOR/'selection.pt',weights_only=True)
    # Both split results are collected before printing; no opportunity to retune.
    data={'unused_selection':(holdout['x'],holdout['y']),'official_test':get_data('test')}
    for split,(x,y) in data.items():
        results={name:predictions(model,x) for name,model in models.items()}
        initial,manual,final=[results[k][0] for k in ('initial','manual','final_reference')]
        comparison_report=comparison(initial,manual,y)
        final_acc=float((final.argmax(1)==y).double().mean()*100)
        before=comparison_report['before_accuracy_pct'];after=comparison_report['after_accuracy_pct']
        report['splits'][split]={'examples':len(y),**comparison_report,
                                'final_reference_accuracy_pct':final_acc,
                                'remaining_gap_pp':final_acc-after,
                                'gap_closed_pct':100*(after-before)/(final_acc-before) if final_acc>before else None,
                                'initial_channel0_active_examples':int(results['initial'][1].sum())}
    initial=models['initial'].state_dict();manual=models['manual'].state_dict()
    report['changed_parameters']={k:int((v!=manual[k]).sum()) for k,v in initial.items()}
    report['total_parameters']=sum(v.numel() for v in initial.values())
    report['limitations']=['One fresh checkpoint/seed; not a multi-seed capability claim.',
                          'Prior aggregate benchmark results were known; new final weights were withheld from editor.',
                          'Practice improvements guided manual decisions; no optimizer, sweep, gradients, or refit.',
                          'The official test set is a previously used public benchmark.',
                          'All manual candidates were frozen before this evaluation; no holdout-driven retuning.']
    out=ROOT/'results/manual-edit.json'
    write_json(out,report)
    print(json.dumps({'splits':report['splits'],'changed_parameters':report['changed_parameters']},indent=2))


if __name__=='__main__':
    main()
