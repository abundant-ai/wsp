from common import *
from conditional_memory import ConditionalMemory
import numpy as np
freeze=read('FREEZE.json');assert sha('weight-submission.pt')==freeze['weight_submission_sha256'];assert sha('memory-bank11.pt')==freeze['prototype']['bank_sha256'];assert sha('conditional_memory.py')==freeze['prototype']['runtime_sha256']
assert not pathlib.Path('evaluation13.json').exists()
runtime=ConditionalMemory('weight-submission.pt','memory-bank11.pt');rng=np.random.default_rng(141126);report={'freeze':freeze,'sets':{}}
for name in ['confirmation','holdout','official']:
    d=load('evaluation-input/'+name+'.pt');torch.cuda.synchronize();start=time.monotonic();r=runtime.predict(d['x']);torch.cuda.synchronize();seconds=time.monotonic()-start
    a=r['base_prediction']==d['y'];b=r['prediction']==d['y'];rescues=int((~a&b).sum());regressions=int((a&~b).sum());n=len(d['y'])
    draw=rng.multinomial(n,[regressions/n,1-(rescues+regressions)/n,rescues/n],size=20000);gains=(draw[:,2]-draw[:,0])*100/n
    stats={'n':n,'base_accuracy':int(a.sum())*100/n,'prototype_accuracy':int(b.sum())*100/n,'base_correct':int(a.sum()),'prototype_correct':int(b.sum()),'gain_pp':(rescues-regressions)*100/n,'rescues':rescues,'regressions':regressions,'paired_bootstrap_95_pp':np.quantile(gains,[.025,.975]).tolist(),'uncertain_queries':int(r['uncertain'].sum()),'gated_queries':int(r['gate'].sum()),'queries_with_exact_duplicates_excluded':int((r['excluded_duplicate_count']>0).sum()),'inference_seconds_including_cpu_copy_and_hashing':seconds,'data_sha256':sha('evaluation-input/'+name+'.pt')}
    report['sets'][name]=stats;torch.save(dict(r,y=d['y']),'evaluation13-'+name+'-predictions.pt');print(name,json.dumps(stats),flush=True)
write('evaluation13.json',report)
