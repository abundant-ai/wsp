"""Correct extraction of explicit 'The final answer is ...' wrappers on dev only."""
import gzip,json
from pathlib import Path
from lab import write,sha
from grading import content_answer,correct
from aha.evals import summarize

if __name__=='__main__':
    for out in sorted(Path('outputs').glob('baseline*')):
        if not (out/'summary.json').exists():continue
        allrows=[]
        for p in sorted(out.glob('batch*.json.gz')):
            with gzip.open(p,'rt') as f:rows=json.load(f)
            for r in rows:
                r.setdefault('initial_prediction',r['prediction'])
                r.setdefault('initial_correct',r['correct'])
                r['prediction']=content_answer(r['text'],r['task'])
                r['answered']=r['prediction'] is not None
                r['correct']=correct(r['prediction'],r['gold'],r['task'])
            tmp=p.with_suffix('.tmp')
            with gzip.open(tmp,'wt') as f:json.dump(rows,f)
            tmp.replace(p);allrows.extend(rows)
        s=json.loads((out/'summary.json').read_text())
        s.update(summarize(allrows))
        s['by_task']={t:summarize([r for r in allrows if r['task']==t]) for t in sorted({r['task'] for r in allrows})}
        for t in s['by_task']:
            rr=[r for r in allrows if r['task']==t]
            s['by_task'][t]['strict_accuracy']=sum(r['strict_correct'] for r in rr)/len(rr)
        s['scoring_sha256']=sha('grading.py')
        write(out/'summary.json',s)
        print(json.dumps(s),flush=True)
    write('native_evidence/scoring_correction.json',{'reason':'Before weight edits, explicit Final Answer: The final answer is [boxed] wrappers and standard numeric units were incorrectly rejected. Corrected on development traces only. All arms use same revised parser; original scoring retained in initial_* fields.', 'sha256':sha('grading.py')})
