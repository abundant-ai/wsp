from lab import *

it = Iteration(2, __file__)
print('DESCRIPTION', json.dumps(it.describe()))
practice = cached('i01-baseline')
s = state('initial.pt')
print('CONV1', s['conv1.weight'].squeeze(1).tolist())
print('CONV1_BIAS', s['conv1.bias'].tolist())
print('CONV2_BIAS', s['conv2.bias'].tolist())
print('HEAD_BIAS', s['head.bias'].tolist())
report = {}
for name, out in [('practice', practice), ('development', it.use_data('development.pt').probe(tag='development-baseline', ids=torch.arange(50000), keep=True))]:
    z, y = out['z'], out['y']
    pred = z.argmax(1)
    entry = metrics(z, y)
    entry['mean_logits'] = z.mean(0).tolist()
    entry['predicted_counts'] = torch.bincount(pred, minlength=10).tolist()
    entry['confusions'] = []
    for c in range(10):
        for p in range(10):
            mask = (y == c) & (pred == p)
            if c != p and mask.sum() >= 10:
                margin = z[mask, p] - z[mask, c]
                entry['confusions'].append({'true': LABELS[c], 'predicted': LABELS[p], 'count': int(mask.sum()), 'margin_quartiles': margin.quantile(torch.tensor([.25,.5,.75])).tolist()})
    for layer in ['a', 'b']:
        act = out[layer]
        entry[layer] = {'mean': act.mean((0,2,3)).tolist(), 'active': (act>0).float().mean((0,2,3)).tolist(), 'max': act.amax((0,2,3)).tolist(), 'class_means': [act[y==c].mean((0,2,3)).tolist() for c in range(10)]}
    report[name] = entry
write('diagnostics/i02-baseline-analysis.json', report)
print('ANALYSIS', json.dumps(report))
it.finish('initial.pt', 'Established labeled development and practice error/activation baselines. No weight edits; current investigation is a causal diagnosis of asymmetric errors and underused features.')
write('research-state.json', {'iteration': 2, 'incumbent': 'iter-02.pt', 'next': 'Inspect dominant confusion and channel contributions before selecting a manually specified intervention.', 'rules': 'No gradients, fitting, automated candidate search, later checkpoints or hidden data.'})
