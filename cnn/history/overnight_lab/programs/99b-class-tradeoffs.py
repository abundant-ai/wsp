from lab import *
check_open()
audit=read('diagnostics/selection-audit.json');bindings=audit['initial_to_current_bindings'];inputs={}
report={'scope':'Descriptive class tradeoffs in already selected initial->bias17->84 trajectory on reused natural editor data. Report all ten class recalls, prediction counts and full confusion-matrix deltas. No bias fitting, revised objective, candidate scores, checkpoint selection or withheld-data access. These are sequential comparisons, not standalone causal effects of later features.','labels':LABELS,'datasets':{}}
for name in ['practice','development']:
    tags={'initial':bindings['practice_initial' if name=='practice' else 'development_initial']['probe'],'bias17':'i17-footwear-offset-'+name,'selected84':'i84-centered-forefoot-'+name};values={k:diag(tag) for k,tag in tags.items()};ref=values['initial'];splits={'all':torch.arange(len(ref['y']))}
    if name=='practice':splits.update(screen=split_ids('screen'),confirmation=split_ids('confirm'))
    result={}
    for split,ix in splits.items():
        stages={};matrices={}
        for k,a in values.items():
            assert torch.equal(a['ids'],ref['ids']) and torch.equal(a['y'],ref['y']);y=a['y'][ix];pred=a['z'][ix].argmax(1);cm=torch.bincount(10*y+pred,minlength=100).view(10,10);matrices[k]=cm;counts=cm.sum(1);recall=cm.diag().double()/counts*100
            assert bool((counts==counts[0]).all());assert abs(float(recall.mean())-float((pred==y).double().mean()*100))<1e-12
            stages[k]={'true_count_per_class':counts.tolist(),'predicted_count_per_class':cm.sum(0).tolist(),'correct_per_class':cm.diag().tolist(),'recall_pct':recall.tolist(),'confusion':cm.tolist()}
        changes={}
        for before,after in [('initial','bias17'),('bias17','selected84'),('initial','selected84')]:
            delta=matrices[after]-matrices[before];changes[before+'_to_'+after]={'net_correct_per_class':delta.diag().tolist(),'net_correct_total':int(delta.diag().sum()),'predicted_count_delta':delta.sum(0).tolist(),'confusion_delta':delta.tolist()}
        result[split]={'stages':stages,'changes':changes};print('CLASS_TRADEOFFS',name,split,json.dumps({'recall_pct':{k:v['recall_pct'] for k,v in stages.items()},'net_correct_per_class':{k:v['net_correct_per_class'] for k,v in changes.items()},'predicted_count_delta_initial_to_selected':changes['initial_to_selected84']['predicted_count_delta']}))
    report['datasets'][name]=result
    inputs.update({name+'_'+k:sha('diagnostics/'+tag+'.pt') for k,tag in tags.items()})
write('diagnostics/i99b-class-tradeoffs.json',report)
rows=read('analysis-ledger.json');rows.append({'name':'i99b-class-tradeoffs','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'All class recalls, prediction counts and confusion deltas from existing accepted-stage natural logits. No fitted biases, alternate scores or selection.'});write('analysis-ledger.json',rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect99b all-class tradeoffs to characterize selected gains and regressions, without revising objective or biases. Refresh analysis-binding index for77 rows and cache verification; prefix/selection remain through99 with230probes. Continue until20:27:31UTC; watchdog sole finalizer.');write('research-state.json',r)
