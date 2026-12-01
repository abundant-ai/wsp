from lab import *

it=Iteration(46,__file__)
s=state(it.base);ceiling=float(s['conv1.bias'][4])
def clamp_overshoot(a):
    a=a.clone();a[:,4].clamp_(max=ceiling);return a
ref=cached('i36-pocket-top-practice');ix=split_ids('confirm')
out=it.probe(tag='darkness-clamped-practice',split='all',intervention=('a',clamp_overshoot),cache='i36-pocket-top-practice',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(tag='darkness-clamped-development',ids=torch.arange(50000),intervention=('a',clamp_overshoot),cache='i02-development-baseline')
base=diag('i36-pocket-top-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
r={'clamp_max':ceiling,'datasets':{}}
for name,a,b in [('practice',ref,out),('development',base,dev)]:
    old=a['z'].argmax(1);new=b['z'].argmax(1);y=a['y'];changed=old!=new
    r['datasets'][name]={'changed':int(changed.sum()),'rescues_by_class':torch.bincount(y[changed&(new==y)],minlength=10).tolist(),'regressions_by_class':torch.bincount(y[changed&(old==y)],minlength=10).tolist(),'mean_absolute_logit_change':float((b['z']-a['z']).abs().mean()),'changed_ids':a['ids'][changed].tolist()}
write('diagnostics/i46-darkness-clamp.json',r);print('CLAMP_CHANGES',json.dumps({k:{x:v for x,v in d.items() if x!='changed_ids'} for k,d in r['datasets'].items()}))
it.finish(it.base,'Causal removal of first-layer channel4 edge overshoots above its exact black-background bias. This leaves lower activations intact and measures whether an existing computation relies on the overshoots. The clamp is a diagnostic intervention, not an architecture-compliant saved weight edit; no candidate selected.')
r=read('research-state.json');r.update(iteration=46,next_iteration=47,incumbent='iter-46.pt',incumbent_hash=sha('iter-46.pt'),updated_unix=time.time(),next='Assess natural classifier dependence on first-layer4 values above its black-field baseline. If the overshoot is essential, do not replace that channel with bounded darkness. The moment-basis channel2 reconstruction worsened and was not edited.');write('research-state.json',r)
