from lab import *
check_open()
report={'scope':'Observed92 failure mechanism only. Compare perchannel ReLU activity and existing mean-centered classcontrast directions between selected84 and fixedfactor2 extrapolation. Allchannels/classes reported in originalorder; no rescaled candidate logits, factor search, layer subset, correctionfit or new scoring. Positive-activity and correlation summaries are diagnostics, not proof of which single pathway caused errors.','datasets':{}}
inputs={}
for name in ['practice','development']:
    old=cached('i84-centered-forefoot-'+name);new=cached('i92-centered-extrapolation-'+name);assert torch.equal(old['ids'],new['ids']);groups={}
    for layer in ['a','b']:
        x=old[layer];y=new[layer];xo=x.flatten(2);yn=y.flatten(2);groups[layer]={'old_positive_fraction':(x>0).float().mean((0,2,3)).tolist(),'new_positive_fraction':(y>0).float().mean((0,2,3)).tolist(),'old_mean':x.mean((0,2,3)).tolist(),'new_mean':y.mean((0,2,3)).tolist(),'old_std':x.std((0,2,3)).tolist(),'new_std':y.std((0,2,3)).tolist()}
    z=old['z'];q=new['z'];z=z-z.mean(0);q=q-q.mean(0);z=z-z.mean(1,keepdim=True);q=q-q.mean(1,keepdim=True);corr=(z*q).sum(0)/(z.square().sum(0)*q.square().sum(0)).sqrt();globalcos=float((z*q).sum()/(z.square().sum()*q.square().sum()).sqrt())
    report['datasets'][name]={'activations':groups,'classcontrast_global_cosine':globalcos,'classcontrast_correlations':corr.tolist(),'classcontrast_std_ratio':(q.std(0)/z.std(0)).tolist(),'observed_paired':paired(old,new)};inputs[name+'_current_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt');inputs[name+'_extrapolation_cache']=sha('cache/i92-centered-extrapolation-'+name+'.pt')
write('diagnostics/i92a-extrapolation-response-drift.json',report);print('EXTRAPOLATION_RESPONSE_DRIFT',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p);rows.append({'name':'i92a-extrapolation-response-drift','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Existingactivation density/moment andclasscontrast direction summaries forcompleted92 only; no candidate score rescaling orfitting.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect92a featureactivity/classcontrast drift toexplainfixedextrapolation failure.92 loses225confirmation/3348development despite meanpreservation1.82e-6. Do not tune factor, layer subset orseed. Current84 selectedthrough92; audits/backups trackedlocally. Continuegroundedstudyuntil20:27:31UTC; independentwatchdog ownsfreeze/cleanup.')
write('research-state.json',r)
