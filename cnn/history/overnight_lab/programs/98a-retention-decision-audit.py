from lab import *
check_open()
ledger=read('ledger.json');rows=[];inputs={};cache={};complete=0;unselected_passes=[]
def natural(h,dataset,n):
    key=(h,dataset,n)
    if key in cache:return cache[key]
    count=4000 if dataset=='practice.pt' else 50000
    for r in reversed(ledger):
        if r['iteration']>n or r['hash']!=h or r['status']!='complete' or r['data_path']!=dataset or r['examples']!=count or r.get('transform')!='None' or r.get('intervention')!='None':continue
        p='diagnostics/'+r['name']+'.pt';d=diag(r['name'])
        if not torch.equal(d['ids'],torch.arange(count)):continue
        ix=split_ids('confirm') if dataset=='practice.pt' else torch.arange(count);correct=int((d['z'][ix].argmax(1)==d['y'][ix]).sum());inputs[p]=sha(p)
        value={'probe':r['name'],'correct':correct,'n':len(ix),'hash':inputs[p]};cache[key]=value;return value
    cache[key]=None;return None
for p in sorted(Path('.').glob('i*.pt.json')):
    meta=read(p);n=int(p.name.split('-',1)[0][1:]);closure=read(f'iter-{n:02}.json');before=sha('initial.pt' if n==1 else f'iter-{n-1:02}.pt');inputs[str(p)]=sha(p);inputs[f'iter-{n:02}.json']=sha(f'iter-{n:02}.json')
    refs={label:natural(h,dataset,n) for label,h,dataset in [('before_confirmation',before,'practice.pt'),('candidate_confirmation',meta['hash'],'practice.pt'),('before_development',before,'development.pt'),('candidate_development',meta['hash'],'development.pt')]}
    record={'candidate':p.name[:-5],'creation_iteration':n,'candidate_hash':meta['hash'],'baseline_hash':before,'selected_in_creation_iteration':closure['hash']==meta['hash'],'reason':meta['reason'],'closure_interpretation':closure['interpretation'],'comparisons':refs,'complete_at_closure':all(v is not None for v in refs.values())}
    if record['complete_at_closure']:
        complete+=1;dc=refs['candidate_confirmation']['correct']-refs['before_confirmation']['correct'];dd=refs['candidate_development']['correct']-refs['before_development']['correct'];record.update(confirmation_correct_delta=dc,development_correct_delta=dd,passes_numeric_rule=dc>0 and dd>=0)
        if record['passes_numeric_rule'] and not record['selected_in_creation_iteration']:unselected_passes.append(record)
    rows.append(record)
report={'at_unix':time.time(),'scope':'Audit of all previously authored candidate retention decisions using only complete canonical natural outputs available by each original iteration closure. No ranking, candidate generation, model forward, retrospective checkpoint selection or assertion that intermediate/diagnostic candidates were eligible. Any unselected numeric pass requires reading its original reason; missing full outputs mean not assessed, not failed.','candidate_count':len(rows),'complete_natural_comparisons':complete,'incomplete_natural_comparisons':len(rows)-complete,'selected_at_creation':sum(r['selected_in_creation_iteration'] for r in rows),'unselected_numeric_passes':unselected_passes,'records':rows}
write('diagnostics/i98a-retention-decision-audit.json',report);print('RETENTION_DECISION_AUDIT',json.dumps({k:v for k,v in report.items() if k!='records'}))
analyses=read('analysis-ledger.json');analyses.append({'name':'i98a-retention-decision-audit','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Recheck original retention decisions against integer correctness counts from existing natural outputs available at each closure. No ranking, candidate generation or retrospective selection.'});write('analysis-ledger.json',analyses)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Review98a original retention decisions and any unselected numeric passes against explicit eligibility. Never retrospectively select a checkpoint. Refresh audit index including i*.pt.json and iter-*.json metadata dependencies. Current84 retained through98; watchdog owns20:27:31freeze.');write('research-state.json',r)
