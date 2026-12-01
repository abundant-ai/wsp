"""Frozen original-versus-edit comparison; only run after editing closes."""
import gzip
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from lab import write, sha


def load_rows(path):
    rows = []
    for p in sorted(Path(path).glob('batch-*.json.gz')):
        with gzip.open(p, 'rt') as f:
            rows.extend(json.load(f))
    return rows


def contrast(before, after):
    a, b = ({r['id']: r for r in rows} for rows in [before, after])
    assert a.keys() == b.keys()
    fixed = sum(not a[k]['correct'] and b[k]['correct'] for k in a)
    lost = sum(a[k]['correct'] and not b[k]['correct'] for k in a)
    n = len(a)
    draw = np.random.default_rng(171126).multinomial(n, [fixed/n, lost/n, 1-(fixed+lost)/n], size=10000)
    mechanisms = {}; detailed = {}
    for label, predicate in [('rescues', lambda x,y:not x['correct'] and y['correct']),
                             ('regressions', lambda x,y:x['correct'] and not y['correct'])]:
        counts = {'cutoff':0, 'no_extracted_answer':0, 'wrong_extracted_answer':0}
        detail = {'cutoff_without_answer':0,'cutoff_with_wrong_answer':0,
                  'terminated_without_answer':0,'terminated_wrong_answer':0}
        for k in a:
            if predicate(a[k], b[k]):
                failed = a[k] if label == 'rescues' else b[k]
                kind = 'cutoff' if failed['cut'] else ('no_extracted_answer' if not failed['answered'] else 'wrong_extracted_answer')
                counts[kind] += 1
                if failed['cut']:
                    detail['cutoff_with_wrong_answer' if failed['answered'] else 'cutoff_without_answer']+=1
                else:
                    detail['terminated_wrong_answer' if failed['answered'] else 'terminated_without_answer']+=1
        mechanisms[label] = counts
        detailed[label] = detail
    return {'n':n, 'rescued':fixed, 'regressed':lost, 'gain_pp':100*(fixed-lost)/n,
            'paired_bootstrap_ci95_pp':np.quantile((draw[:,0]-draw[:,1])*100/n,[.025,.975]).tolist(),
            'failure_categories':mechanisms,'detailed_failure_categories':detailed}


def main():
    frozen = json.loads(Path('freeze.json').read_text())
    if frozen['submission']:
        assert sha(frozen['submission']) == frozen['incumbent']['sha256']
    assert sha(frozen['noop'])==frozen['noop_sha256']
    from model import build_checkpoint
    noop_model='models/candidate-'+sha(frozen['noop'])[:16]
    build_checkpoint('models/original',noop_model,frozen['noop'])
    assert sha(Path(noop_model)/'model.safetensors')==sha('models/base/model.safetensors')
    rows = json.loads(Path('sealed/test.json').read_text())
    tasks = sorted({r['task'] for r in rows})
    longrows = []
    for task in tasks:
        levels = sorted({r['level'] for r in rows if r['task'] == task})
        for level in levels:
            longrows += [r for r in rows if r['task']==task and r['level']==level][:32//len(levels)]
    report = {'freeze':frozen, 'test_sha256':sha('sealed/test.json'), 'protocols':{},
              'scope':'Matched native Gemma original/edit; repeated questions from Qwen experiments, held out from Gemma editing; one greedy response'}
    for budget, items in [(8192, rows), (28672, longrows)]:
        summaries, answers = {}, {}
        for name, patch in [('original', None), ('noop',frozen['noop']), ('edited', frozen['submission'])]:
            out = Path('sealed')/f'{name}_{budget}'
            if not (out/'summary.json').exists():
                if name == 'edited' and patch is None:
                    shutil.copytree(Path('sealed')/f'original_{budget}', out, dirs_exist_ok=True)
                    summary = json.loads((out/'summary.json').read_text())
                    summary.update(name=name, reused_identical_baseline=True)
                    write(out/'summary.json', summary)
                else:
                    request = {'name':name, 'rows':items, 'patch':patch, 'mode':'native', 'max_tokens':budget, 'seed':0}
                    p = Path('sealed')/f'{name}_{budget}-request.json'
                    write(p, request)
                    subprocess.run([sys.executable,'generate.py',str(p),'--output',str(out)],check=True)
            summaries[name] = json.loads((out/'summary.json').read_text())
            answers[name] = load_rows(out)
            assert len(answers[name]) == len(items)
            assert all(r['prompt_protocol']=='native_chat_token_ids_v2' for r in answers[name])
            summaries[name]['macro_accuracy'] = float(np.mean([
                np.mean([r['correct'] for r in answers[name] if r['task']==t]) for t in tasks]))
        original_ids={r['id']:r['prompt_token_ids'] for r in answers['original']}
        assert all(r['prompt_token_ids']==original_ids[r['id']] for name in ['noop','edited'] for r in answers[name])
        by_task = {t:contrast([r for r in answers['original'] if r['task']==t],
                             [r for r in answers['edited'] if r['task']==t]) for t in tasks}
        report['protocols'][str(budget)] = {'n':len(items), 'summaries':summaries,
            'comparisons':{'all':contrast(answers['original'],answers['edited']), 'by_task':by_task}}
        for baseline, candidate, key in [('original','noop','noop_vs_original'),('noop','edited','edited_vs_noop')]:
            report['protocols'][str(budget)][key]={'all':contrast(answers[baseline],answers[candidate]),
                'by_task':{t:contrast([r for r in answers[baseline] if r['task']==t],
                                     [r for r in answers[candidate] if r['task']==t])for t in tasks}}
        report['unix'] = time.time()
        write('sealed/result.json',report)
    Path('EVALUATION_DONE').write_text('Both frozen comparisons complete\n')


if __name__ == '__main__':
    main()
