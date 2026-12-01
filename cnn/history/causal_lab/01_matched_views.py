from common import *
guard();assert torch.cuda.is_available();m=load_model('input/base.pt').cuda();d=dataset('discovery');pathlib.Path('cache').mkdir(exist_ok=True)
report={};base=None
for view in ['clean','left','right','up','down','dim','bright']:
    r=forward(m,d['x'],view,keep=True);r.update(y=d['y'],ids=d['ids']);torch.save(r,'cache/discovery-'+view+'.pt');record('full_forward',len(d['y']),__file__,view)
    if view=='clean':base=r
    stats=metrics(r['z'],d['y'],base['z']);p=base['z'].argmax(1);ok=p==d['y'];new=r['z'].argmax(1)==d['y']
    errors=torch.bincount(10*d['y'][~ok&new]+p[~ok&new],minlength=100).reshape(10,10)
    vals,ids=errors.flatten().topk(5);stats['largest_rescued_confusions']=[{'true':int(i//10),'predicted':int(i%10),'n':int(v)} for i,v in zip(ids,vals)]
    report[view]=stats;print(view,json.dumps(stats),flush=True)
write('matched-views01.json',report)
# A multi-pass diagnostic reference: no claim of fixed-architecture implementation.
zs=[load('cache/discovery-'+view+'.pt')['z'] for view in ['clean','left','right','up','down']]
avg=torch.stack(zs).mean(0);gap=base['z'].topk(2,dim=1).values.diff(dim=1).abs().flatten();conditional=torch.where((gap<1)[:,None],avg,base['z'])
reference={'all_five_view_average':metrics(avg,d['y'],base['z']),'conditional_margin_below_one':metrics(conditional,d['y'],base['z']),'conditional_fraction':float((gap<1).float().mean()),'valid_weight_submission':False,'inference':'Up to five model forwards; includes additional views.'}
write('multipass-reference01.json',reference);print('MULTIPASS_REFERENCE',json.dumps(reference),flush=True)
