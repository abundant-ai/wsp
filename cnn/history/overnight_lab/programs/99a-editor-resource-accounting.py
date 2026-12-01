from lab import *
from collections import defaultdict
check_open()
ledger=read('ledger.json');assert all(r['status']=='complete' for r in ledger)
snapshot=Path('diagnostics/i99a-ledger-snapshot.json');assert not snapshot.exists();snapshot.write_bytes(Path('ledger.json').read_bytes())
inputs={'ledger_snapshot':sha(snapshot)};identity_sets=defaultdict(set)
def totals(rows):return {'probes':len(rows),'forward_batches':sum(r['batches'] for r in rows),'image_evaluations':sum(r['examples'] for r in rows),'reported_probe_elapsed_seconds':sum(r['seconds'] for r in rows)}
def kind(r):
    t=r.get('transform')!='None';i=r.get('intervention')!='None'
    return 'transform_and_intervention' if t and i else 'transform_only' if t else 'intervention_only' if i else 'natural'
report={'scope':'Resource accounting of completed editor ledger through99; counts executions, including synthetic/transformed inputs and cached partial forwards. Reported probe elapsed time includes CPU copies and metrics, not pure GPU kernel time, author training, wall-clock hosting, analysis or tool overhead. Natural sample identity counts use source-dataset path and recorded IDs; transformed/synthetic requests are excluded from unique natural samples. No model execution, candidate ranking or selection.','through_iteration':max(r['iteration'] for r in ledger),'total':totals(ledger),'by_execution':{k:totals([r for r in ledger if bool(r['cache'])==v]) for k,v in [('cached_partial',True),('full',False)]},'by_request':{k:totals([r for r in ledger if kind(r)==k]) for k in ['natural','transform_only','intervention_only','transform_and_intervention']},'by_source_dataset':{k:totals([r for r in ledger if r['data_path']==k]) for k in sorted({r['data_path'] for r in ledger})},'closed_iterations':len(list(Path('.').glob('iter-*.json'))),'authored_candidate_checkpoints':len(list(Path('.').glob('i*.pt.json')))}
for r in ledger:
    if kind(r)!='natural':continue
    path='diagnostics/'+r['name']+'.pt';d=diag(r['name']);assert hashlib.sha256(d['ids'].numpy().tobytes()).hexdigest()==r['ids_hash'];identity_sets[r['data_path']].update(d['ids'].tolist());inputs[path]=sha(path)
report['unique_natural_source_ids']={k:len(v) for k,v in identity_sets.items()}
assert sum(v['image_evaluations'] for v in report['by_request'].values())==report['total']['image_evaluations']
write('diagnostics/i99a-editor-resource-accounting.json',report);print('EDITOR_RESOURCE_ACCOUNTING',json.dumps(report))
analyses=read('analysis-ledger.json');analyses.append({'name':'i99a-editor-resource-accounting','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Ledger aggregation and recorded natural sample-ID union only; no model scores calculated or selection.'});write('analysis-ledger.json',analyses)
r=read('research-state.json');r.update(updated_unix=time.time(),next='99 GPU float64 control preserved every initial/current prediction on54000 editor images, same rescue/regression counts.99a editor resource accounting completed from immutable ledger snapshot. Refresh audits through99 and76 analysis rows, verify cache backup, and continue read-only research until20:27:31UTC. Independent watchdog owns freeze/evaluation/deletion; final reports only after actual frozen results.');write('research-state.json',r)
