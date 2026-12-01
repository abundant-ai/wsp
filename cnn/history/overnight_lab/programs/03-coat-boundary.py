from lab import *

it = Iteration(3, __file__)
def reduce_coat(s):
    s['head.bias'][4] -= .5
p = it.edit('coat-offset', reduce_coat, reason='Coat receives 6,415 predictions for 5,000 development coats. Pullover-to-coat and shirt-to-coat errors dominate their reverse confusions; a fixed half-logit reduction tests an excessive general coat preference.')
out = it.probe(p, tag='coat-offset-practice', split='all', keep=True)
initial = cached('i01-baseline')
confirm = split_ids('confirm')
print('CONFIRM_PAIRED', paired({k:v[confirm] if isinstance(v,torch.Tensor) and len(v)==4000 else v for k,v in initial.items()}, {k:v[confirm] if isinstance(v,torch.Tensor) and len(v)==4000 else v for k,v in out.items()}))
it.use_data('development.pt')
dev = it.probe(p, tag='coat-offset-development', ids=torch.arange(50000), cache='i02-development-baseline')
base = cached('i02-development-baseline')
print('DEVELOPMENT_PAIRED', paired(base,dev))
weights = state('initial.pt')['head.weight'].view(10,16,5,5)
z, y = base['z'], base['y']; pred = z.argmax(1)
data = it.data['x']
report = {}
for true, predicted in [(2,2),(2,4),(4,4),(4,2),(6,6),(6,4),(4,6),(0,0),(0,6),(6,0)]:
    mask = (y==true)&(pred==predicted)
    b = base['b'][mask]
    entry = {'count':int(mask.sum()), 'intensity':float(data[mask].mean()), 'foreground_fraction':float((data[mask]>.2).float().mean()), 'coat_minus_pullover_channel_contribution':((weights[4]-weights[2])*b).sum((2,3)).mean(0).tolist(), 'coat_minus_shirt_channel_contribution':((weights[4]-weights[6])*b).sum((2,3)).mean(0).tolist(), 'mean_feature_maps':b.mean(0).tolist()}
    report[f'{LABELS[true]}_as_{LABELS[predicted]}']=entry
write('diagnostics/i03-error-decomposition.json',report)
print('ERROR_DECOMPOSITION', json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='mean_feature_maps'} for k,v in report.items()}))
baseacc = metrics(initial['z'][confirm],initial['y'][confirm])['accuracy']
editacc = metrics(out['z'][confirm],out['y'][confirm])['accuracy']
# Only choose between this single manually specified hypothesis and the incumbent.
selected = p if editacc>baseacc else it.base
it.finish(selected, f'A single half-logit coat offset tested the large asymmetric coat confusion. Confirmation accuracy: baseline {baseacc:.4f}, candidate {editacc:.4f}. Channel-level error decomposition saved for subsequent reasoning.')
write('research-state.json', {'iteration':3,'incumbent':'iter-03.pt','next':'Analyze coat/pullover/shirt feature computations and controlled invariances; class offset is only a boundary control.'})
