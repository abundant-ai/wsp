from lab import *
check_open()
report={'scope':'Optimistic isolated-readout rescue bound for new89 side separator at the already-fixed rows1:5,outercols0/4, using the established unit-feature gain2. A mean-preserving added bag term is <=2*cue because its unconditional mean is nonnegative. Count missed truebags whose current deficit is <=2*cue, ignoring all possible regressions and all feature-slot/pocket losses. This is not a realizable-model accuracy or a selection; no gain/location/threshold search. Actual capacity would need a separate measured realization.','datasets':{}}
inputs={}
for name in ['practice','development']:
    ref=cached('i84-centered-forefoot-'+name);feature=cached('i89-background-separator-'+name);assert torch.equal(ref['ids'],feature['ids'])
    cue=feature['b'][:,4,1:5][:,:,[0,4]].mean((1,2));z=ref['z'];y=ref['y'];pred=z.argmax(1);deficit=z.max(1).values-z[:,8];missed=(y==8)&(pred!=8);possible=missed&(2*cue>=deficit)
    r={'missed_bags':int(missed.sum()),'missed_bags_with_nonzero_cue':int((missed&(cue>0)).sum()),'optimistic_rescuable_count':int(possible.sum()),'potential_ids':ref['ids'][possible].tolist(),'potential_details':[{'id':int(ref['ids'][i]),'cue':float(cue[i]),'deficit':float(deficit[i]),'current_prediction':int(pred[i])} for i in torch.where(possible)[0]],'unconditional_cue_mean':float(cue.mean())}
    if name=='practice':
        ix=split_ids('confirm');r['confirmation_optimistic_rescuable_count']=int(possible[ix].sum())
    report['datasets'][name]=r;inputs[name+'_current_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt');inputs[name+'_new_feature_cache']=sha('cache/i89-background-separator-'+name+'.pt')
write('diagnostics/i89a-background-bag-rescue-bound.json',report);print('BACKGROUND_BAG_RESCUE_BOUND',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i89a-background-bag-rescue-bound','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'One explicitly fixedgain2 optimistic isolated bag-rescue bound using current deficits. No full altered logits, accuracy, coefficient sweep or model selection; regressions/capacity excluded.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect89a optimistic fixedgain2 bag rescue upperbound before anycapacityrealization.89 masks areexactbinary andsynthetics rejectedges/nonzeroink, but leg/shoe hardgroups do not separate; do not tune thresholdwidths. Bagprobe may still lack enough margin to matter. Current84 remainsselected through89; audits need88/89 candidates and lateranalysisrows, backupsnewcaches pending.')
write('research-state.json',r)
