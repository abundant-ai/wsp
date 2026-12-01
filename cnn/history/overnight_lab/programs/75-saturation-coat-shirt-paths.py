from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
it=Iteration(75,__file__);it.use_data('development.pt')
base=cached('i59-centered-parity-development');raw=diag('i74-midpoint_clip-development');mean_delta=(raw['z']-base['z']).mean(0);centered=raw['z']-mean_delta
ids=torch.where((base['y']==4)|(base['y']==6))[0];s=state(it.base);cap=.5*float(s['conv1.weight'][3].sum())+float(s['conv1.bias'][3])
def clip_brightness(a):
    a=a.clone();a[:,3]=a[:,3].clamp_max(cap);return a
out=it.probe(tag='saturation-coat-shirt-features',ids=ids,intervention=('a',clip_brightness),keep=True)
assert torch.equal(out['ids'],base['ids'][ids]);replay_error=float((out['z']-raw['z'][ids]).abs().max());assert replay_error<3e-6
h=s['head.weight'].view(10,16,5,5);delta_b=out['b']-base['b'][ids];contrib=(delta_b*(h[4]-h[6])).sum((2,3));observed=(out['z'][:,4]-out['z'][:,6])-(base['z'][ids,4]-base['z'][ids,6]);formula_error=float((contrib.sum(1)-observed).abs().max());assert formula_error<2e-5
old=base['z'][ids].argmax(1);new=centered[ids].argmax(1);y=base['y'][ids];groups={'rescued_shirt_from_coat':(y==6)&(old==4)&(new==6),'regressed_coat_to_shirt':(y==4)&(old==4)&(new==6),'stable_correct_coat':(y==4)&(old==4)&(new==4),'stable_correct_shirt':(y==6)&(old==6)&(new==6)}
report={'scope':'Observed brightness3 clipping effects on existing coat-minus-shirt head contributions. Per-channel terms sum to the measured margin change. No readout edit, feature selection or candidate scoring.','replay_max_error':replay_error,'decomposition_max_error':formula_error,'mean_correction_coat_minus_shirt':float(-mean_delta[4]+mean_delta[6]),'groups':{},'head_margin_maps':(h[4]-h[6]).tolist()}
fig,axes=plt.subplots(4,8,figsize=(13,8));samples=[]
for row,(name,mask) in enumerate(groups.items()):
    n=int(mask.sum());report['groups'][name]={'count':n,'mean_channel_margin_changes':contrib[mask].mean(0).tolist() if n else [],'mean_channel_feature_changes':delta_b[mask].mean((0,2,3)).tolist() if n else [],'mean_input_brightness':float(it.data['x'][ids[mask]].mean()) if n else None,'mean_coat_shirt_margin_before':float((base['z'][ids[mask],4]-base['z'][ids[mask],6]).mean()) if n else None,'mean_coat_shirt_margin_after':float((centered[ids[mask],4]-centered[ids[mask],6]).mean()) if n else None}
    take=torch.where(mask)[0][:8]
    for col in range(8):
        ax=axes[row,col]
        if col>=len(take):ax.axis('off');continue
        i=take[col];sid=int(ids[i]);ax.imshow(it.data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} {LABELS[int(y[i])]}\nm{float(base["z"][sid,4]-base["z"][sid,6]):+.2f}->{float(centered[sid,4]-centered[sid,6]):+.2f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'group':name,'id':sid})
    axes[row,0].set_ylabel(name,fontsize=7)
fig.tight_layout();fig.savefig('diagnostics/i75-saturation-coat-shirt-examples.png',dpi=130);plt.close(fig);report['samples']=samples;report['montage_selection']='First8 IDs per documented existing decision-change group, without ranking by channel response.'
write('diagnostics/i75-saturation-coat-shirt-paths.json',report);print('SATURATION_COAT_SHIRT_PATHS',json.dumps({k:v for k,v in report.items() if k not in ['head_margin_maps','samples']}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i75-saturation-margin-decomposition','source':__file__,'source_hash':sha(__file__),'inputs':{'base_cache':sha('cache/i59-centered-parity-development.pt'),'raw_control':sha('diagnostics/i74-midpoint_clip-development.pt'),'observed_feature_probe':sha('cache/i75-saturation-coat-shirt-features.pt'),'checkpoint':sha(it.base),'development_images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Exact decomposition of already observed saturation coat-minus-shirt margin into16existing channel contributions, with prior74 unconditional mean correction. Feature probe is separately ledger-logged. No alternative classifier or selection.'});write(p,rows)
it.finish(it.base,'Measured saturation paths on all10000development coats/shirts, reproducing previous74 logits and decomposing margin changes. No candidate edit or selection.')
r=read('research-state.json');r.update(iteration=75,next_iteration=76,incumbent='iter-75.pt',incumbent_hash=sha('iter-75.pt'),updated_unix=time.time(),next='Inspect75 existing coat-shirt channel contribution changes and first-ID images. Saturation74 loses91development/12confirmation; halfgain loses135development/17confirmation. Do not realize either wholesale or sweep caps/gains. Any restricted route needs a mechanistic explanation and full natural validation. Current59 stays.');write('research-state.json',r)
