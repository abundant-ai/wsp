import os
if os.path.exists('inspect.py'): os.remove('inspect.py')
import torch, json
from pathlib import Path
from lab import Iteration, state, metrics
torch.set_printoptions(precision=3, linewidth=180, sci_mode=False)
it=Iteration(1,__file__)
print(it.describe())
s=state(it.base)
print('CONV1',s['conv1.weight'][:,0], 'BIAS',s['conv1.bias'])
print('CONV2_BIAS',s['conv2.bias'])
print('HEAD_BIAS',s['head.bias'])
r=it.probe(tag='baseline_practice',ids=range(4000),keep=True)
print('METRICS',json.dumps(metrics(r['z'],r['y'])))
print('A_MEAN',r['a'].mean((0,2,3)))
print('B_MEAN',r['b'].mean((0,2,3)))
w=s['head.weight'].view(10,16,5,5)
print('HEAD_CHANNEL_MEAN',w.mean((2,3)))
print('HEAD_SPATIAL_MEAN',w.mean(1))
print('HEAD_FLIP_ASYMMETRY', (w-w.flip(-1)).square().mean().sqrt(), 'MAGNITUDE',w.square().mean().sqrt())
it.use_data('development.pt')
it.probe(tag='baseline_development',ids=range(50000))
notes='Initial inspection: measure class confusion, channel activation scales, and spatial asymmetry before proposing any edits. No candidate yet.\n'
Path('RESEARCH.txt').write_text(notes)
