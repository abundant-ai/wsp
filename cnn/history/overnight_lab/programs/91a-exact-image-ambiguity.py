from lab import *
from collections import defaultdict,Counter
check_open()
datasets={name:torch.load(name+'.pt',weights_only=True) for name in ['practice','development']};groups=defaultdict(list);inputs={}
for name,d in datasets.items():
    a=diag('i84-centered-forefoot-'+name);assert torch.equal(a['ids'],torch.arange(len(d['y'])));assert torch.equal(a['y'],d['y']);pred=a['z'].argmax(1)
    for i in range(len(d['y'])):
        key=hashlib.sha256(d['x'][i].numpy().tobytes()).hexdigest();groups[key].append({'dataset':name,'id':i,'truth':int(d['y'][i]),'prediction':int(pred[i])})
    inputs[name+'_data']=sha(name+'.pt');inputs[name+'_current_logits']=sha('diagnostics/i84-centered-forefoot-'+name+'.pt')
repeated=[];contradictory=[];pred_disagreement=[];total_minimum_errors=0
for key,entries in groups.items():
    if len(entries)<2:continue
    first=entries[0];x=datasets[first['dataset']]['x'][first['id']]
    assert all(torch.equal(x,datasets[e['dataset']]['x'][e['id']]) for e in entries)
    counts=Counter(e['truth'] for e in entries);minimum=len(entries)-max(counts.values());total_minimum_errors+=minimum;item={'image_hash':key,'count':len(entries),'label_counts':dict(counts),'empirical_minimum_errors':minimum,'current_errors':sum(e['truth']!=e['prediction'] for e in entries),'entries':entries};repeated.append(item)
    if len(counts)>1:contradictory.append(item)
    if len({e['prediction'] for e in entries})>1:pred_disagreement.append(item)
summary={}
for name in ['practice','development','combined']:
    minimum=0;rows_in_repeated=0;conflictrows=0;conflicts=0;selected_errors=0;n=sum(len(d['y']) for d in datasets.values()) if name=='combined' else len(datasets[name]['y'])
    for entries in groups.values():
        subset=entries if name=='combined' else [e for e in entries if e['dataset']==name]
        if len(subset)<2:continue
        rows_in_repeated+=len(subset);counts=Counter(e['truth'] for e in subset);minimum+=len(subset)-max(counts.values())
        if len(counts)>1:conflicts+=1;conflictrows+=len(subset);selected_errors+=sum(e['truth']!=e['prediction'] for e in subset)
    summary[name]={'n':n,'rows_in_repeated_groups':rows_in_repeated,'contradictory_groups':conflicts,'rows_in_contradictory_groups':conflictrows,'exact_collision_minimum_errors':minimum,'finite_sample_deterministic_accuracy_ceiling_pct':100*(n-minimum)/n,'current_errors_on_contradictory_groups':selected_errors}
report={'scope':'Editor-only exact pixel identity audit, motivated by visually ambiguous clothing errors. Hashes are confirmed by exact tensor equality before counting conflictinglabels. The ceiling is solely a finite-sample bound for identical inputs with conflicting labels, not a Bayes/generalization estimate or evidence that other errors are irreducible. No approximate neighbors, label edits, filtering, trained lookup/prediction function, model forwards or weights. Existing predictions used only to count errors in collisiongroups.','datasets':summary,'repeated_group_count':len(repeated),'cross_dataset_repeated_groups':sum(len({e['dataset'] for e in g['entries']})>1 for g in repeated),'contradictory_groups':contradictory,'same_input_prediction_disagreements':pred_disagreement}
write('diagnostics/i91a-exact-image-ambiguity.json',report);print('EXACT_IMAGE_AMBIGUITY',json.dumps({k:v for k,v in report.items() if k not in ['contradictory_groups','same_input_prediction_disagreements']}));print('CONTRADICTORY_EXAMPLES',json.dumps(contradictory[:12]))
p=Path('analysis-ledger.json');rows=read(p);rows.append({'name':'i91a-exact-image-ambiguity','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Exact image equality, label conflict counts and existingprediction errors only. No approximation, fitting, editedlogits or model selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect91a exactduplicate labelconflicts only as narrow finite-sample limitation, not a claim aboutgeneralization or ambiguousnonidenticalimages.91 bothmarginalprojection lost6confirmation/tieddevelopment; closedlineprojection family. Current84 remains through91. Finalauditorspreparedlocally andgated; no withhelddataread. Continueuntil20:27:31UTC.')
write('research-state.json',r)
