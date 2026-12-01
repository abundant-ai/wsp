from lab import *
check_open()
audit=read('diagnostics/selection-audit.json');bindings=audit['initial_to_current_bindings']
report={'scope':'Descriptive probability quality from existing natural editor logits at initial, bias-only17 and selected84. Fixed ten equal-width confidence bins, multiclass Brier score (sum across classes), and cross entropy. No temperature fitting, bin optimization, new model execution, edited scores or checkpoint selection. Editor data are adaptively reused; calibration statistics are not independent validation.','datasets':{}}
inputs={}
def summarize(z,y):
    logp=z.double().log_softmax(1);p=logp.exp();n=len(y);truth=F.one_hot(y,10).double();ce=-logp[torch.arange(n),y];brier=(p-truth).square().sum(1);confidence,pred=p.max(1);correct=pred==y;bins=[];ece=0.
    for i in range(10):
        m=(confidence>=i/10)&((confidence<(i+1)/10) if i<9 else (confidence<=1))
        count=int(m.sum());acc=float(correct[m].double().mean()) if count else None;conf=float(confidence[m].mean()) if count else None
        if count:ece+=count/n*abs(acc-conf)
        bins.append({'left':i/10,'right':(i+1)/10,'count':count,'accuracy':acc,'mean_confidence':conf})
    return {'n':n,'accuracy_pct':float(correct.double().mean()*100),'cross_entropy':float(ce.mean()),'brier_sum':float(brier.mean()),'ece_10_equal_width':ece,'mean_confidence':float(confidence.mean()),'reliability_bins':bins,'class_cross_entropy':[float(ce[y==c].mean()) for c in range(10)],'class_brier':[float(brier[y==c].mean()) for c in range(10)]},ce,brier,correct
for name in ['practice','development']:
    tags={'initial':bindings['practice_initial' if name=='practice' else 'development_initial']['probe'],'bias_only17':'i17-footwear-offset-'+name,'selected84':'i84-centered-forefoot-'+name}
    values={k:diag(v) for k,v in tags.items()};ref=values['initial']
    for k,a in values.items():
        assert torch.equal(a['ids'],ref['ids']) and torch.equal(a['y'],ref['y'])
        inputs[name+'_'+k]=sha('diagnostics/'+tags[k]+'.pt')
    splits={'all':torch.arange(len(ref['y']))}
    if name=='practice':splits.update(screen=split_ids('screen'),confirmation=split_ids('confirm'))
    out={}
    for split,ix in splits.items():
        scores={k:summarize(a['z'][ix],a['y'][ix]) for k,a in values.items()};result={'stages':{k:v[0] for k,v in scores.items()},'paired_changes':{}}
        for before,after in [('initial','bias_only17'),('bias_only17','selected84'),('initial','selected84')]:
            a,b=scores[before],scores[after];dc=b[1]-a[1];db=b[2]-a[2];groups={}
            for group,m in [('both_correct',a[3]&b[3]),('rescued',~a[3]&b[3]),('regressed',a[3]&~b[3]),('both_wrong',~a[3]&~b[3])]:
                groups[group]={'n':int(m.sum()),'cross_entropy_delta_sum':float(dc[m].sum()),'brier_delta_sum':float(db[m].sum())}
            assert abs(sum(g['cross_entropy_delta_sum'] for g in groups.values())-float(dc.sum()))<1e-9
            result['paired_changes'][before+'_to_'+after]={'mean_cross_entropy_delta':float(dc.mean()),'mean_brier_delta':float(db.mean()),'cross_entropy_improved':int((dc<0).sum()),'cross_entropy_worsened':int((dc>0).sum()),'cross_entropy_delta_quartiles':dc.quantile(torch.tensor([.25,.5,.75],dtype=torch.double)).tolist(),'correctness_groups':groups}
        out[split]=result
        print('PROBABILITY_QUALITY',name,split,json.dumps({'stages':{k:{f:v[0][f] for f in ['accuracy_pct','cross_entropy','brier_sum','ece_10_equal_width','mean_confidence']} for k,v in scores.items()},'paired_changes':result['paired_changes']}))
    report['datasets'][name]=out
write('diagnostics/i97a-probability-quality.json',report)
rows=read('analysis-ledger.json');rows.append({'name':'i97a-probability-quality','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Double-precision softmax of unchanged stored logits; cross entropy, multiclass Brier, fixed confidence-bin reliability and paired loss decomposition. No fitted calibration or candidate scores.'});write('analysis-ledger.json',rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Interpret97a probability quality of initial/bias17/selected84 on reused editor logits. No calibration fitting or model changes. Current84 retained through97; next model iteration98. Refresh audits through97 including72 analysis rows. Watchdog owns20:27:31freeze; continue adaptive investigation until then.');write('research-state.json',r)
