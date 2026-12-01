import json, torch
from pathlib import Path
from lab import Iteration, metrics, paired, diag
it=Iteration(1,__file__)
reason='Pullover-to-coat confusion is much larger than the reverse (78 vs 19 practice examples). Test a hand-set modest relative threshold correction: pullover +0.4 logit, coat -0.25. No fitted coefficients.'
def change(s):
 s['head.bias'][2]+=0.4
 s['head.bias'][4]-=0.25
p=it.edit('pullover_coat_threshold',change,reason=reason)
r=it.probe(p=p,tag='candidate_practice',ids=range(4000))
print('PAIRED_PRACTICE',paired(diag('i01-baseline_practice'),r))
it.use_data('development.pt')
d=it.probe(p=p,tag='candidate_development',ids=range(50000))
base=diag('i01-baseline_development')
delta=paired(base,d);print('PAIRED_DEVELOPMENT',delta)
accept=delta['gain']>0
evidence=reason+' Development paired result '+json.dumps(delta)+'. '+('Accepted.' if accept else 'Rejected.')
it.finish(p if accept else it.base,evidence)
with Path('RESEARCH.txt').open('a') as f:f.write('\nRound 1: '+evidence+'\n')
