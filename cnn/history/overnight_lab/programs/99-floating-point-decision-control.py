from lab import *
import lab
it=Iteration(99,__file__)
audit=read('diagnostics/selection-audit.json');bindings=audit['initial_to_current_bindings'];assert sha(it.base)==audit['current_hash']
report={'scope':'Numerical control for small accepted accuracy gains: evaluate initial and retained checkpoints with the exact stored float32 weights/input values promoted to float64, on the allocated GPU. Checkpoints remain unchanged float32; this is a diagnostic execution intervention, ineligible for selection. Four logged full forwards, no gradients, fitting, altered architecture, coefficients or checkpoint choice. Compare argmax decisions and gain counts to original float32 logits. This is a precision cross-check, not an independent implementation or exact-real arithmetic proof.','datasets':{}}
inputs={'initial_checkpoint':sha('initial.pt'),'selected_checkpoint':sha(it.base)}
original_load=lab.load
def promoted_load(path):return original_load(path).double()
def promoted_input(x):return x.double()
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');stage_results={};outputs={};native={}
    for stage,checkpoint in [('initial','initial.pt'),('selected',it.base)]:
        ref_tag=bindings['practice_initial' if name=='practice' else 'development_initial']['probe'] if stage=='initial' else 'i84-centered-forefoot-'+name
        ref=diag(ref_tag);native[stage]=ref
        try:
            lab.load=promoted_load;out=it.probe(checkpoint,tag='float64-'+stage+'-'+name,ids=torch.arange(n),transform=promoted_input)
        finally:lab.load=original_load
        assert out['z'].dtype==torch.float64 and torch.equal(out['ids'],ref['ids']) and torch.equal(out['y'],ref['y'])
        error=(out['z']-ref['z'].double()).abs();oldpred=ref['z'].argmax(1);newpred=out['z'].argmax(1);flips=oldpred!=newpred;top=ref['z'].topk(2,dim=1).values;gap=top[:,0]-top[:,1]
        outputs[stage]=out;stage_results[stage]={'max_logit_difference':float(error.max()),'mean_absolute_logit_difference':float(error.mean()),'prediction_changes':int(flips.sum()),'correct_float32':int((oldpred==out['y']).sum()),'correct_float64':int((newpred==out['y']).sum()),'min_float32_top2_gap':float(gap.min()),'float32_gaps_below_twice_observed_max_error':int((gap<=2*error.max()).sum()),'changed_records':[{'id':int(out['ids'][i]),'truth':int(out['y'][i]),'float32_prediction':int(oldpred[i]),'float64_prediction':int(newpred[i]),'float32_gap':float(gap[i]),'sample_max_logit_error':float(error[i].max())} for i in torch.where(flips)[0]]}
        inputs[name+'_'+stage+'_native_logits']=sha('diagnostics/'+ref_tag+'.pt');inputs[name+'_'+stage+'_double_logits']=sha('diagnostics/i99-float64-'+stage+'-'+name+'.pt')
    groups={'all':torch.arange(n)}
    if name=='practice':groups.update(screen=split_ids('screen'),confirmation=split_ids('confirm'))
    gains={}
    for split,ix in groups.items():
        gains[split]={}
        for precision,values in [('float32',native),('float64',outputs)]:
            a=values['initial']['z'][ix].argmax(1)==values['initial']['y'][ix];b=values['selected']['z'][ix].argmax(1)==values['selected']['y'][ix]
            gains[split][precision]={'n':len(ix),'rescued':int((~a&b).sum()),'regressed':int((a&~b).sum()),'net_correct_gain':int(b.sum()-a.sum())}
    report['datasets'][name]={'stages':stage_results,'gain_comparison':gains};print('PRECISION_DECISION_CONTROL',name,json.dumps(report['datasets'][name]))
write('diagnostics/i99-floating-point-decision-control.json',report)
analyses=read('analysis-ledger.json');analyses.append({'name':'i99-floating-point-decision-control','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':'Four logged full GPU float64 diagnostic executions of unmodified stored initial/selected float32 checkpoint values. Explicit input promotion logged as transform, so excluded from selection audit.','cached_score_operations':'Compare native and promoted precision logits, argmax changes and paired gain counts. No coefficients fitted or selection.'});write('analysis-ledger.json',analyses)
it.finish(it.base,'GPU float64 numerical decision control on initial/selected model values. Stored checkpoint dtypes/weights unchanged; no candidate or selection.')
r=read('research-state.json');r.update(iteration=99,next_iteration=100,incumbent='iter-99.pt',incumbent_hash=sha('iter-99.pt'),updated_unix=time.time(),next='Inspect99 numerical decision control without changing checkpoint or precision for final evaluation. Current84 retained through99. Refresh audits and caches after last diagnostics; no new cache files. Continue until20:27:31UTC; independent watchdog alone freezes/evaluates/deletes.');write('research-state.json',r)
